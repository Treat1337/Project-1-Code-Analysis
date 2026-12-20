from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import tree_sitter_cpp
from torch import Tensor, nn
from tree_sitter import Language, Parser

from app.services.code_preprocessing import (
    STATIC_FEATURE_NAMES,
    StaticFeatureScaler,
    clean_cpp_code,
    safe_extract_static_features,
)

ASTNN_BASELINE_VERSION = "astnn-v1-baseline"
ASTNN_STATIC_VERSION = "astnn-v2-static"


ASTNN_HIDDEN_SIZE = 128
ASTNN_EMBEDDING_SIZE = 128
ASTNN_MAX_NODES = 4096
ASTNN_MAX_STATEMENTS = 256
ASTNN_UNKNOWN_TOKEN = "<UNK>"

AstTree = tuple[int, tuple["AstTree", ...]]

_SKIP_TOP_LEVEL_TYPES = {"comment", "preproc_include", "using_declaration"}


def create_cpp_parser() -> Parser:
    return Parser(Language(tree_sitter_cpp.language()))


def _terminal_label(node: Any, source: bytes) -> str:
    if not node.is_named:
        return node.type
    text = source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
    if node.type in {"identifier", "field_identifier", "type_identifier"}:
        return "IDENTIFIER"
    if re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[uUlLfF]*", text):
        return "NUMBER"
    if text.startswith(("'", '"')):
        return "STRING"
    return node.type


def _statement_nodes(root: Any) -> list[Any]:
    statements: list[Any] = []
    for top_level in root.named_children:
        if top_level.type in _SKIP_TOP_LEVEL_TYPES:
            continue
        if top_level.type == "function_definition":
            body = next(
                (child for child in top_level.named_children if child.type == "compound_statement"),
                None,
            )
            if body is not None:
                statements.extend(
                    child for child in body.named_children if child.type != "comment"
                )
                continue
        statements.append(top_level)
    if not statements:
        statements.extend(
            child for child in root.named_children if child.type not in _SKIP_TOP_LEVEL_TYPES
        )
    return statements[:ASTNN_MAX_STATEMENTS]


def _collect_node_sequence(node: Any, source: bytes, seq: list[str], budget: list[int]) -> None:
    """Iteratively collect DFS pre-order AST node tokens within node budget."""
    stack: list[Any] = [node]
    while stack and budget[0] > 0:
        curr = stack.pop()
        if curr.type == "comment":
            continue
        budget[0] -= 1
        if curr.child_count == 0:
            seq.append(_terminal_label(curr, source))
            continue
        seq.append(curr.type)
        # Push children in reverse order so left-to-right DFS order is preserved
        for child in reversed(curr.children):
            stack.append(child)


def extract_ast_token_sequences(codes: list[str], parser: Parser) -> list[list[str]]:
    """Extract DFS AST node token sequences from C++ code samples using tree-sitter-cpp."""
    sequences: list[list[str]] = []
    for code in codes:
        cleaned = clean_cpp_code(code) or code
        source = cleaned.encode("utf-8", errors="replace")
        root = parser.parse(source).root_node
        seq: list[str] = []
        budget = [ASTNN_MAX_NODES]
        for node in _statement_nodes(root):
            _collect_node_sequence(node, source, seq, budget)
            if budget[0] <= 0:
                break
        sequences.append(seq)
    return sequences


def build_ast_vocabulary(
    codes: list[str],
    parser: Parser,
    min_count: int = 1,
) -> dict[str, int]:
    """Build AST vocabulary with min_count filtering and <UNK> token handling."""
    counts: Counter[str] = Counter()
    for seq in extract_ast_token_sequences(codes, parser):
        counts.update(seq)
    tokens = {ASTNN_UNKNOWN_TOKEN}
    for token, count in counts.items():
        if count >= min_count:
            tokens.add(token)
    return {token: index for index, token in enumerate(sorted(tokens))}


def pretrain_ast_word2vec(
    sequences: list[list[str]],
    vocabulary: dict[str, int],
    embedding_size: int = ASTNN_EMBEDDING_SIZE,
    window: int = 5,
    epochs: int = 5,
    batch_size: int = 2048,
    negatives: int = 5,
    device: torch.device | None = None,
    seed: int = 42,
    max_pairs: int = 250_000,
) -> Tensor:
    """Pretrain Skip-Gram Word2Vec embeddings on parsed C++ AST node sequences."""
    vocab_size = len(vocabulary)
    unknown_id = vocabulary[ASTNN_UNKNOWN_TOKEN]
    dev = device or torch.device("cpu")

    rng = random.Random(seed)
    pairs_center: list[int] = []
    pairs_ctx: list[int] = []
    seen_pairs = 0
    for seq in sequences:
        ids = [vocabulary.get(tok, unknown_id) for tok in seq]
        n = len(ids)
        for i, center in enumerate(ids):
            left = max(0, i - window)
            right = min(n, i + window + 1)
            for j in range(left, right):
                if j != i:
                    seen_pairs += 1
                    if len(pairs_center) < max_pairs:
                        pairs_center.append(center)
                        pairs_ctx.append(ids[j])
                    else:
                        replace_idx = rng.randrange(seen_pairs)
                        if replace_idx < max_pairs:
                            pairs_center[replace_idx] = center
                            pairs_ctx[replace_idx] = ids[j]

    if not pairs_center or vocab_size < 2:
        emb = torch.empty((vocab_size, embedding_size), dtype=torch.float32)
        nn.init.xavier_uniform_(emb)
        return emb

    centers_t = torch.tensor(pairs_center, dtype=torch.long, device=dev)
    contexts_t = torch.tensor(pairs_ctx, dtype=torch.long, device=dev)
    del pairs_center, pairs_ctx

    in_embed = nn.Embedding(vocab_size, embedding_size).to(dev)
    out_embed = nn.Embedding(vocab_size, embedding_size).to(dev)
    nn.init.uniform_(in_embed.weight, -0.5 / embedding_size, 0.5 / embedding_size)
    nn.init.zeros_(out_embed.weight)

    optimizer = torch.optim.Adam(
        list(in_embed.parameters()) + list(out_embed.parameters()), lr=2e-3
    )

    num_pairs = centers_t.size(0)
    for _ in range(epochs):
        perm = torch.randperm(num_pairs, device=dev)
        for start in range(0, num_pairs, batch_size):
            idx = perm[start : start + batch_size]
            c_batch = centers_t[idx]
            pos_batch = contexts_t[idx]
            neg_batch = torch.randint(
                0, vocab_size, (c_batch.size(0), negatives), device=dev
            )

            v_c = in_embed(c_batch)  # [B, D]
            v_pos = out_embed(pos_batch)  # [B, D]
            v_neg = out_embed(neg_batch)  # [B, K, D]

            pos_score = (v_c * v_pos).sum(dim=-1)
            neg_score = torch.bmm(v_neg, v_c.unsqueeze(-1)).squeeze(-1)

            loss = (
                -nn.functional.logsigmoid(pos_score).mean()
                - nn.functional.logsigmoid(-neg_score).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        weights = in_embed.weight.detach().cpu().clone()
    return weights


def encode_ast(
    code: str,
    vocabulary: dict[str, int],
    parser: Parser,
    *,
    allow_empty: bool = False,
) -> list[AstTree]:
    cleaned = clean_cpp_code(code) or code
    source = cleaned.encode("utf-8", errors="replace")
    root = parser.parse(source).root_node
    unknown_id = vocabulary[ASTNN_UNKNOWN_TOKEN]
    budget = ASTNN_MAX_NODES

    def encode_node_iterative(start_node: Any) -> AstTree:
        nonlocal budget
        # Stack items: (is_exit, node_or_token_id, child_count)
        stack: list[tuple[bool, Any, int]] = [(False, start_node, 0)]
        results: list[AstTree] = []
        while stack:
            is_exit, payload, child_count = stack.pop()
            if is_exit:
                if child_count == 0:
                    results.append((payload, ()))
                else:
                    children = tuple(results[-child_count:])
                    del results[-child_count:]
                    results.append((payload, children))
                continue

            node = payload
            if budget <= 0:
                results.append((unknown_id, ()))
                continue
            budget -= 1
            label = _terminal_label(node, source) if node.child_count == 0 else node.type
            token_id = vocabulary.get(label, unknown_id)
            non_comment_children = [c for c in node.children if c.type != "comment"]
            if not non_comment_children:
                results.append((token_id, ()))
            else:
                stack.append((True, token_id, len(non_comment_children)))
                for child in reversed(non_comment_children):
                    stack.append((False, child, 0))
        return results[0]

    trees: list[AstTree] = []
    for node in _statement_nodes(root):
        if budget <= 0:
            break
        trees.append(encode_node_iterative(node))
    if not trees and not allow_empty:
        trees.append((unknown_id, ()))
    return trees


class ChildSumTreeLSTM(nn.Module):
    def __init__(self, vocabulary_size: int, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_size)
        self.input_gates = nn.Linear(embedding_size, 3 * hidden_size)
        self.hidden_gates = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.input_forget = nn.Linear(embedding_size, hidden_size)
        self.hidden_forget = nn.Linear(hidden_size, hidden_size, bias=False)
        self.hidden_size = hidden_size

    def encode_tree(self, tree: AstTree) -> tuple[Tensor, Tensor]:
        """Iteratively encode a single AST tree into (hidden, cell) tensors."""
        stack: list[tuple[bool, AstTree]] = [(False, tree)]
        results: list[tuple[Tensor, Tensor]] = []
        while stack:
            is_exit, node = stack.pop()
            token_id, children = node
            if is_exit:
                child_count = len(children)
                child_states = results[-child_count:]
                del results[-child_count:]
                child_h = torch.stack([state[0] for state in child_states])
                child_c = torch.stack([state[1] for state in child_states])
                embedding = self.embedding.weight[token_id]
                summed_h = child_h.sum(dim=0)
                input_gate, output_gate, update = (
                    self.input_gates(embedding) + self.hidden_gates(summed_h)
                ).chunk(3, dim=-1)
                forget_gates = torch.sigmoid(
                    self.input_forget(embedding).unsqueeze(0) + self.hidden_forget(child_h)
                )
                cell = torch.sigmoid(input_gate) * torch.tanh(update) + (
                    forget_gates * child_c
                ).sum(dim=0)
                hidden = torch.sigmoid(output_gate) * torch.tanh(cell)
                results.append((hidden, cell))
            elif not children:
                embedding = self.embedding.weight[token_id]
                input_gate, output_gate, update = self.input_gates(embedding).chunk(3, dim=-1)
                cell = torch.sigmoid(input_gate) * torch.tanh(update)
                hidden = torch.sigmoid(output_gate) * torch.tanh(cell)
                results.append((hidden, cell))
            else:
                stack.append((True, node))
                for child in reversed(children):
                    stack.append((False, child))
        return results[0]

    def encode_forest(self, trees: list[AstTree]) -> Tensor:
        """Level-batched bottom-up encoding of a forest of ASTs into [len(trees), hidden_size]."""
        if not trees:
            return self.embedding.weight.new_zeros((0, self.hidden_size))

        # Iterative post-order traversal to assign node ids, heights, and child links
        node_tokens: list[int] = []
        node_heights: list[int] = []
        node_children: list[list[int]] = []
        root_ids: list[int] = []

        for tree in trees:
            stack: list[tuple[bool, AstTree]] = [(False, tree)]
            sub_ids: list[int] = []
            while stack:
                is_exit, node = stack.pop()
                token_id, children = node
                if is_exit:
                    c_cnt = len(children)
                    c_ids = sub_ids[-c_cnt:]
                    del sub_ids[-c_cnt:]
                    h = 1 + max(node_heights[cid] for cid in c_ids)
                    gid = len(node_tokens)
                    node_tokens.append(token_id)
                    node_heights.append(h)
                    node_children.append(c_ids)
                    sub_ids.append(gid)
                elif not children:
                    gid = len(node_tokens)
                    node_tokens.append(token_id)
                    node_heights.append(0)
                    node_children.append([])
                    sub_ids.append(gid)
                else:
                    stack.append((True, node))
                    for child in reversed(children):
                        stack.append((False, child))
            root_ids.append(sub_ids[0])

        max_height = max(node_heights)
        levels: list[list[int]] = [[] for _ in range(max_height + 1)]
        for gid, h in enumerate(node_heights):
            levels[h].append(gid)

        # Record (level, local_pos) for each gid so edges gather in O(E) without O(H*N) cat
        gid_to_lvl_pos: list[tuple[int, int]] = [(0, 0)] * len(node_tokens)
        for lvl, level_gids in enumerate(levels):
            for local_pos, gid in enumerate(level_gids):
                gid_to_lvl_pos[gid] = (lvl, local_pos)

        device = self.embedding.weight.device
        level_h_tensors: list[Tensor] = []
        level_c_tensors: list[Tensor] = []

        # Height 0: leaves (no children -> hidden_gates(0) == 0)
        leaf_gids = levels[0]
        leaf_tok_t = torch.tensor([node_tokens[g] for g in leaf_gids], dtype=torch.long, device=device)
        leaf_emb = self.embedding(leaf_tok_t)
        i_g, o_g, u_g = self.input_gates(leaf_emb).chunk(3, dim=-1)
        leaf_c = torch.sigmoid(i_g) * torch.tanh(u_g)
        leaf_h = torch.sigmoid(o_g) * torch.tanh(leaf_c)
        level_h_tensors.append(leaf_h)
        level_c_tensors.append(leaf_c)

        # Heights 1..max_height: batched internal nodes, gathering children per child_level in O(E)
        for h in range(1, max_height + 1):
            lvl_gids = levels[h]
            n_lvl = len(lvl_gids)
            tok_t = torch.tensor([node_tokens[g] for g in lvl_gids], dtype=torch.long, device=device)
            emb = self.embedding(tok_t)

            by_clvl: dict[int, tuple[list[int], list[int]]] = {}
            for local_i, gid in enumerate(lvl_gids):
                for c_gid in node_children[gid]:
                    clvl, cpos = gid_to_lvl_pos[c_gid]
                    bucket = by_clvl.get(clvl)
                    if bucket is None:
                        by_clvl[clvl] = ([local_i], [cpos])
                    else:
                        bucket[0].append(local_i)
                        bucket[1].append(cpos)

            p_parts: list[Tensor] = []
            ch_parts: list[Tensor] = []
            cc_parts: list[Tensor] = []
            for clvl, (p_list, c_list) in by_clvl.items():
                p_parts.append(torch.tensor(p_list, dtype=torch.long, device=device))
                c_idx = torch.tensor(c_list, dtype=torch.long, device=device)
                ch_parts.append(level_h_tensors[clvl][c_idx])
                cc_parts.append(level_c_tensors[clvl][c_idx])

            p_idx = p_parts[0] if len(p_parts) == 1 else torch.cat(p_parts, dim=0)
            child_h = ch_parts[0] if len(ch_parts) == 1 else torch.cat(ch_parts, dim=0)
            child_c = cc_parts[0] if len(cc_parts) == 1 else torch.cat(cc_parts, dim=0)

            summed_h = child_h.new_zeros((n_lvl, self.hidden_size)).index_add(0, p_idx, child_h)
            i_g, o_g, u_g = (self.input_gates(emb) + self.hidden_gates(summed_h)).chunk(3, dim=-1)

            forget_in = self.input_forget(emb)[p_idx]
            forget_gates = torch.sigmoid(forget_in + self.hidden_forget(child_h))
            weighted_c = forget_gates * child_c

            base_c = torch.sigmoid(i_g) * torch.tanh(u_g)
            lvl_c = base_c.index_add(0, p_idx, weighted_c)
            lvl_h = torch.sigmoid(o_g) * torch.tanh(lvl_c)

            level_h_tensors.append(lvl_h)
            level_c_tensors.append(lvl_c)

        # Gather root hidden states per root level in O(num_roots)
        roots_by_lvl: dict[int, tuple[list[int], list[int]]] = {}
        for r_i, r_gid in enumerate(root_ids):
            rlvl, rpos = gid_to_lvl_pos[r_gid]
            bucket = roots_by_lvl.get(rlvl)
            if bucket is None:
                roots_by_lvl[rlvl] = ([r_i], [rpos])
            else:
                bucket[0].append(r_i)
                bucket[1].append(rpos)

        if len(roots_by_lvl) == 1:
            rlvl, (_, rpos_list) = next(iter(roots_by_lvl.items()))
            r_idx = torch.tensor(rpos_list, dtype=torch.long, device=device)
            return level_h_tensors[rlvl][r_idx]

        out = leaf_h.new_zeros((len(root_ids), self.hidden_size))
        for rlvl, (r_out_list, rpos_list) in roots_by_lvl.items():
            out_idx = torch.tensor(r_out_list, dtype=torch.long, device=device)
            r_idx = torch.tensor(rpos_list, dtype=torch.long, device=device)
            out = out.index_copy(0, out_idx, level_h_tensors[rlvl][r_idx])
        return out


class ASTNNClassifier(nn.Module):
    def __init__(
        self,
        vocabulary_size: int,
        class_count: int,
        pretrained_embeddings: Tensor | None = None,
        dropout: float = 0.3,
        hidden_size: int = ASTNN_HIDDEN_SIZE,
        embedding_size: int = ASTNN_EMBEDDING_SIZE,
        static_feature_dim: int = 0,
        mlp_hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.embedding_size = int(embedding_size)
        self.static_feature_dim = int(static_feature_dim)
        self.class_count = int(class_count)

        self.tree_encoder = ChildSumTreeLSTM(
            vocabulary_size, self.embedding_size, self.hidden_size
        )
        if pretrained_embeddings is not None:
            with torch.no_grad():
                self.tree_encoder.embedding.weight.copy_(pretrained_embeddings)
        self.statement_encoder = nn.GRU(
            self.hidden_size,
            self.hidden_size // 2,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(self.hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
        if self.static_feature_dim > 0:
            combined_dim = self.hidden_size + self.static_feature_dim
            self.classifier: nn.Module = nn.Sequential(
                nn.Linear(combined_dim, mlp_hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden_size, class_count),
            )
        else:
            self.classifier = nn.Linear(self.hidden_size, class_count)

    def encode_ast_batch(self, batch: list[list[AstTree]]) -> Tensor:
        """Encode a batch of statement-level AST forests into [batch_size, hidden_size]."""
        ref_param = self.tree_encoder.embedding.weight
        if not batch:
            return ref_param.new_zeros((0, self.hidden_size))

        non_empty_indices: list[int] = []
        lengths: list[int] = []
        all_trees: list[AstTree] = []
        for idx, sample in enumerate(batch):
            if sample:
                non_empty_indices.append(idx)
                lengths.append(len(sample))
                all_trees.extend(sample)

        if not non_empty_indices:
            return ref_param.new_zeros((len(batch), self.hidden_size))

        all_stmt_vecs = self.tree_encoder.encode_forest(all_trees)
        splits = torch.split(all_stmt_vecs, lengths, dim=0)
        padded = nn.utils.rnn.pad_sequence(splits, batch_first=True)
        max_len = padded.size(1)

        packed = nn.utils.rnn.pack_padded_sequence(
            padded, lengths, batch_first=True, enforce_sorted=False
        )
        encoded_packed, _ = self.statement_encoder(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(
            encoded_packed, batch_first=True, total_length=max_len
        )

        attn_logits = self.attention(encoded).squeeze(-1)
        len_t = torch.tensor(lengths, dtype=torch.long, device=encoded.device)
        mask = torch.arange(max_len, device=encoded.device).unsqueeze(0) >= len_t.unsqueeze(1)
        attn_logits = attn_logits.masked_fill(mask, float("-inf"))
        weights = torch.softmax(attn_logits, dim=-1)
        pooled_non_empty = torch.sum(encoded * weights.unsqueeze(-1), dim=1)

        if len(non_empty_indices) == len(batch):
            return pooled_non_empty

        out = ref_param.new_zeros((len(batch), self.hidden_size))
        idx_t = torch.tensor(non_empty_indices, dtype=torch.long, device=encoded.device)
        return out.index_copy(0, idx_t, pooled_non_empty)

    def forward(
        self,
        batch: list[list[AstTree]],
        static_features: Tensor | None = None,
    ) -> Tensor:
        ast_vecs = self.encode_ast_batch(batch)
        if self.static_feature_dim > 0:
            if static_features is None:
                raise ValueError(
                    "static_features tensor is required when static_feature_dim > 0"
                )
            static_vec = static_features.to(device=ast_vecs.device, dtype=ast_vecs.dtype)
            if static_vec.ndim == 1:
                static_vec = static_vec.unsqueeze(0)
            if static_vec.shape != (ast_vecs.shape[0], self.static_feature_dim):
                raise ValueError(
                    f"Expected static_features shape {(ast_vecs.shape[0], self.static_feature_dim)}, "
                    f"got {tuple(static_vec.shape)}"
                )
            combined = torch.cat([self.dropout(ast_vecs), static_vec], dim=-1)
            return self.classifier(combined)
        return self.classifier(self.dropout(ast_vecs))


class TrainedASTNNModel:
    def __init__(
        self, model_dir: Path, metadata: dict[str, Any], device: torch.device
    ) -> None:
        self.device = device
        self.labels: list[str] = metadata["labels"]
        self.vocabulary: dict[str, int] = metadata["vocabulary"]
        self.use_static_features = bool(metadata.get("use_static_features", False))
        self.model_version = str(
            metadata.get(
                "model_version",
                ASTNN_STATIC_VERSION if self.use_static_features else ASTNN_BASELINE_VERSION,
            )
        )
        if self.model_version not in {ASTNN_BASELINE_VERSION, ASTNN_STATIC_VERSION}:
            raise ValueError(
                f"Incompatible ASTNN checkpoint version '{self.model_version}'. "
                f"Supported: {ASTNN_BASELINE_VERSION}, {ASTNN_STATIC_VERSION}."
            )
        if self.model_version == ASTNN_STATIC_VERSION:
            self.use_static_features = True

        self.scaler: StaticFeatureScaler | None = None
        static_dim = 0
        if self.use_static_features:
            expected_names = metadata.get("static_feature_names", list(STATIC_FEATURE_NAMES))
            if list(expected_names) != list(STATIC_FEATURE_NAMES):
                raise ValueError(
                    f"Checkpoint static_feature_names mismatch: {expected_names} != {list(STATIC_FEATURE_NAMES)}"
                )
            scaler_name = str(metadata.get("scaler_file", "scaler.json"))
            scaler_path = model_dir / scaler_name
            if not scaler_path.is_file():
                raise FileNotFoundError(
                    f"ASTNN static-feature checkpoint requires scaler at {scaler_path}"
                )
            self.scaler = StaticFeatureScaler.load(scaler_path)
            static_dim = len(STATIC_FEATURE_NAMES)

        hidden_size = int(metadata.get("hidden_size", ASTNN_HIDDEN_SIZE))
        embedding_size = int(metadata.get("embedding_size", ASTNN_EMBEDDING_SIZE))
        mlp_hidden_size = int(metadata.get("mlp_hidden_size", 128))
        self.parser = create_cpp_parser()
        self.model = ASTNNClassifier(
            len(self.vocabulary),
            len(self.labels),
            hidden_size=hidden_size,
            embedding_size=embedding_size,
            static_feature_dim=static_dim,
            mlp_hidden_size=mlp_hidden_size,
        )
        try:
            state = torch.load(model_dir / "model.pt", map_location=device, weights_only=True)
            self.model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                f"Failed to load ASTNN checkpoint (version={self.model_version}) from {model_dir}: {exc}"
            ) from exc
        self.model.to(device)
        self.model.eval()

    def predict_batch(self, codes: list[str]) -> list[dict[str, Any]]:
        if not codes:
            return []
        with torch.no_grad():
            trees_batch = [
                encode_ast(code or "", self.vocabulary, self.parser, allow_empty=False)
                for code in codes
            ]
            static_tensor: Tensor | None = None
            if self.use_static_features and self.scaler is not None:
                raw_feats = [safe_extract_static_features(code or "") for code in codes]
                scaled = self.scaler.transform(raw_feats)
                static_tensor = torch.tensor(scaled, dtype=torch.float32, device=self.device)
            logits = self.model(trees_batch, static_features=static_tensor)
            probabilities = torch.softmax(logits, dim=-1)
            confidences, indices = torch.max(probabilities, dim=-1)
        return [
            {
                "available": True,
                "label": self.labels[int(idx)],
                "confidence": round(float(conf), 4),
                "model_version": self.model_version,
                "note": "Experimental prediction only; never overrides the compiler or test runner verdict.",
            }
            for conf, idx in zip(confidences.tolist(), indices.tolist())
        ]

    def predict(
        self,
        code: str,
        _compiler_message: str = "",
        _problem_description: str = "",
        _sample_input: str = "",
        _sample_output: str = "",
        **_kwargs: Any,
    ) -> dict[str, Any]:
        return self.predict_batch([code])[0]
