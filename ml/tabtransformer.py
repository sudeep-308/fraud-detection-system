"""
TabTransformer Neural Network for Tabular Fraud Detection (NumPy implementation).
Implements the exact architecture from the BAI503 ML Report (Fig. 2):
1. Column Embedding Layer (one embedding table per categorical column)
2. Stack of N Transformer Encoder Blocks (Multi-Head Self-Attention + Residual + LayerNorm + FFN)
3. Continuous Features LayerNorm (bypassing Transformer)
4. Concatenation of contextual embeddings + normalized continuous features
5. MLP Classifier with ReLU hidden layers + Sigmoid output
6. Weighted Binary Cross-Entropy loss + Adam optimizer + Early Stopping on validation PR-AUC
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


class LayerNorm:
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        self.dim = dim
        self.eps = eps
        self.gamma = np.ones((1, dim), dtype=np.float64)
        self.beta = np.zeros((1, dim), dtype=np.float64)
        self.cache: dict | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x: (..., dim)
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.dim)
        mean = np.mean(x_2d, axis=-1, keepdims=True)
        var = np.var(x_2d, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x_2d - mean) * inv_std
        out = self.gamma * x_hat + self.beta
        self.cache = {"x_hat": x_hat, "inv_std": inv_std, "orig_shape": orig_shape}
        return out.reshape(orig_shape)

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        assert self.cache is not None
        x_hat = self.cache["x_hat"]
        inv_std = self.cache["inv_std"]
        orig_shape = self.cache["orig_shape"]
        dout_2d = dout.reshape(-1, self.dim)
        m = dout_2d.shape[0]

        dgamma = np.sum(dout_2d * x_hat, axis=0, keepdims=True)
        dbeta = np.sum(dout_2d, axis=0, keepdims=True)

        dx_hat = dout_2d * self.gamma
        dx = (
            inv_std
            / self.dim
            * (
                self.dim * dx_hat
                - np.sum(dx_hat, axis=-1, keepdims=True)
                - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
            )
        )
        return dx.reshape(orig_shape), {"gamma": dgamma, "beta": dbeta}

    def params(self) -> dict[str, np.ndarray]:
        return {"gamma": self.gamma, "beta": self.beta}


class TransformerBlock:
    """Single Transformer Encoder Block: Multi-Head Self-Attention + FFN with Residual & LayerNorm."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, rng: np.random.Generator) -> None:
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        scale = np.sqrt(2.0 / d_model)
        self.W_q = rng.normal(0.0, scale, (d_model, d_model))
        self.W_k = rng.normal(0.0, scale, (d_model, d_model))
        self.W_v = rng.normal(0.0, scale, (d_model, d_model))
        self.W_o = rng.normal(0.0, scale, (d_model, d_model))

        self.W1 = rng.normal(0.0, np.sqrt(2.0 / d_model), (d_model, ffn_dim))
        self.b1 = np.zeros((1, ffn_dim), dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / ffn_dim), (ffn_dim, d_model))
        self.b2 = np.zeros((1, d_model), dtype=np.float64)

        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.cache: dict = {}
        self.last_attn_weights: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x: (B, S, d_model)
        B, S, D = x.shape
        H, dh = self.num_heads, self.d_head

        Q = (x @ self.W_q).reshape(B, S, H, dh).transpose(0, 2, 1, 3)  # (B, H, S, dh)
        K = (x @ self.W_k).reshape(B, S, H, dh).transpose(0, 2, 1, 3)
        V = (x @ self.W_v).reshape(B, S, H, dh).transpose(0, 2, 1, 3)

        scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(dh)  # (B, H, S, S)
        attn = softmax(scores, axis=-1)
        self.last_attn_weights = attn  # (B, H, S, S)

        context = (attn @ V).transpose(0, 2, 1, 3).reshape(B, S, D)
        attn_out = context @ self.W_o
        x1 = self.ln1.forward(x + attn_out)

        # FFN
        h_pre = x1 @ self.W1 + self.b1
        h = relu(h_pre)
        ffn_out = h @ self.W2 + self.b2
        x2 = self.ln2.forward(x1 + ffn_out)

        self.cache = {
            "x": x,
            "Q": Q,
            "K": K,
            "V": V,
            "attn": attn,
            "context": context,
            "x1": x1,
            "h_pre": h_pre,
            "h": h,
        }
        return x2

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        c = self.cache
        B, S, D = c["x"].shape
        H, d_head = self.num_heads, self.d_head

        dx1_plus_ffn, ln2_grads = self.ln2.backward(dout)
        dffn_out = dx1_plus_ffn

        dW2 = np.einsum("bsd,bsf->df", c["h"], dffn_out)
        db2 = np.sum(dffn_out, axis=(0, 1), keepdims=False).reshape(1, D)
        dh = dffn_out @ self.W2.T
        dh_pre = dh * (c["h_pre"] > 0.0)
        dW1 = np.einsum("bsd,bsf->df", c["x1"], dh_pre)
        db1 = np.sum(dh_pre, axis=(0, 1), keepdims=False).reshape(1, -1)
        dx1_from_ffn = dh_pre @ self.W1.T

        dx1 = dx1_plus_ffn + dx1_from_ffn
        dx_plus_attn, ln1_grads = self.ln1.backward(dx1)
        dattn_out = dx_plus_attn

        dW_o = np.einsum("bsd,bse->de", c["context"], dattn_out)
        dcontext = (dattn_out @ self.W_o.T).reshape(B, S, H, d_head).transpose(0, 2, 1, 3)

        dattn = dcontext @ c["V"].transpose(0, 1, 3, 2)
        dV = c["attn"].transpose(0, 1, 3, 2) @ dcontext

        # Softmax backward
        sum_attn_dattn = np.sum(c["attn"] * dattn, axis=-1, keepdims=True)
        dscores = c["attn"] * (dattn - sum_attn_dattn) / np.sqrt(d_head)

        dQ = dscores @ c["K"]
        dK = dscores.transpose(0, 1, 3, 2) @ c["Q"]

        dQ_flat = dQ.transpose(0, 2, 1, 3).reshape(B, S, D)
        dK_flat = dK.transpose(0, 2, 1, 3).reshape(B, S, D)
        dV_flat = dV.transpose(0, 2, 1, 3).reshape(B, S, D)

        dW_q = np.einsum("bsd,bse->de", c["x"], dQ_flat)
        dW_k = np.einsum("bsd,bse->de", c["x"], dK_flat)
        dW_v = np.einsum("bsd,bse->de", c["x"], dV_flat)

        dx_from_attn = dQ_flat @ self.W_q.T + dK_flat @ self.W_k.T + dV_flat @ self.W_v.T
        dx = dx_plus_attn + dx_from_attn

        grads = {
            "W_q": dW_q,
            "W_k": dW_k,
            "W_v": dW_v,
            "W_o": dW_o,
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "ln1_gamma": ln1_grads["gamma"],
            "ln1_beta": ln1_grads["beta"],
            "ln2_gamma": ln2_grads["gamma"],
            "ln2_beta": ln2_grads["beta"],
        }
        return dx, grads

    def params(self) -> dict[str, np.ndarray]:
        return {
            "W_q": self.W_q,
            "W_k": self.W_k,
            "W_v": self.W_v,
            "W_o": self.W_o,
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "ln1_gamma": self.ln1.gamma,
            "ln1_beta": self.ln1.beta,
            "ln2_gamma": self.ln2.gamma,
            "ln2_beta": self.ln2.beta,
        }


class TabTransformerModel:
    """
    Full TabTransformer model for binary fraud classification.
    """

    def __init__(
        self,
        cat_cardinalities: list[int],
        num_continuous: int,
        d_embed: int = 16,
        num_blocks: int = 3,
        num_heads: int = 4,
        mlp_hidden: tuple[int, int] = (64, 32),
        seed: int = 42,
    ) -> None:
        self.cat_cardinalities = cat_cardinalities
        self.num_cat = len(cat_cardinalities)
        self.num_continuous = num_continuous
        self.d_embed = d_embed
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.mlp_hidden = mlp_hidden

        rng = np.random.default_rng(seed)

        # Column embedding tables (one per categorical column)
        self.embeddings = [
            rng.normal(0.0, 0.1, (card, d_embed)) for card in cat_cardinalities
        ]

        # Transformer encoder stack
        self.blocks = [
            TransformerBlock(d_embed, num_heads, d_embed * 2, rng)
            for _ in range(num_blocks)
        ]

        # Continuous feature LayerNorm
        self.cont_ln = LayerNorm(num_continuous)

        # MLP Classifier
        mlp_in = self.num_cat * d_embed + num_continuous
        h1, h2 = mlp_hidden
        self.mlp_W1 = rng.normal(0.0, np.sqrt(2.0 / mlp_in), (mlp_in, h1))
        self.mlp_b1 = np.zeros((1, h1), dtype=np.float64)
        self.mlp_W2 = rng.normal(0.0, np.sqrt(2.0 / h1), (h1, h2))
        self.mlp_b2 = np.zeros((1, h2), dtype=np.float64)
        self.mlp_W3 = rng.normal(0.0, np.sqrt(2.0 / h2), (h2, 1))
        self.mlp_b3 = np.zeros((1, 1), dtype=np.float64)

        self.cache: dict = {}
        self.history: list[dict] = []

    def _named_params(self) -> dict[str, np.ndarray]:
        p: dict[str, np.ndarray] = {}
        for i, emb in enumerate(self.embeddings):
            p[f"emb_{i}"] = emb
        for b_idx, block in enumerate(self.blocks):
            for k, v in block.params().items():
                p[f"b{b_idx}_{k}"] = v
        p["cont_ln_gamma"] = self.cont_ln.gamma
        p["cont_ln_beta"] = self.cont_ln.beta
        p["mlp_W1"] = self.mlp_W1
        p["mlp_b1"] = self.mlp_b1
        p["mlp_W2"] = self.mlp_W2
        p["mlp_b2"] = self.mlp_b2
        p["mlp_W3"] = self.mlp_W3
        p["mlp_b3"] = self.mlp_b3
        return p

    def forward(self, x_cat: np.ndarray, x_num: np.ndarray) -> np.ndarray:
        B = x_cat.shape[0]
        # Gather column embeddings: (B, num_cat, d_embed)
        emb_cols = [self.embeddings[i][x_cat[:, i]] for i in range(self.num_cat)]
        x_seq = np.stack(emb_cols, axis=1)

        # Transformer blocks
        h_seq = x_seq
        for block in self.blocks:
            h_seq = block.forward(h_seq)

        cat_flat = h_seq.reshape(B, self.num_cat * self.d_embed)
        num_norm = self.cont_ln.forward(x_num)
        concat = np.concatenate([cat_flat, num_norm], axis=1)

        # MLP
        z1 = concat @ self.mlp_W1 + self.mlp_b1
        a1 = relu(z1)
        z2 = a1 @ self.mlp_W2 + self.mlp_b2
        a2 = relu(z2)
        logits = a2 @ self.mlp_W3 + self.mlp_b3
        probs = sigmoid(logits).reshape(-1)

        self.cache = {
            "x_cat": x_cat,
            "concat": concat,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "probs": probs,
        }
        return probs

    def backward(self, y_true: np.ndarray, pos_weight: float) -> dict[str, np.ndarray]:
        c = self.cache
        B = len(y_true)
        probs = c["probs"]
        y = y_true.astype(np.float64)

        # Weighted BCE gradient wrt logits:
        # L = - [pos_weight * y * log(p) + (1-y) * log(1-p)]
        # dL/dlogit = (p - y) * (pos_weight*y + (1-y)) / B  (approx exact for weighted BCE)
        sample_weights = np.where(y > 0.5, pos_weight, 1.0)
        # Exact derivative of -(w*y*log(p) + (1-y)*log(1-p)) wrt logit:
        # = p*(w*y + (1-y)) - w*y
        dlogits = ((probs * (pos_weight * y + (1.0 - y)) - pos_weight * y) / B).reshape(B, 1)

        grads: dict[str, np.ndarray] = {}
        grads["mlp_W3"] = c["a2"].T @ dlogits
        grads["mlp_b3"] = np.sum(dlogits, axis=0, keepdims=True)

        da2 = dlogits @ self.mlp_W3.T
        dz2 = da2 * (c["z2"] > 0.0)
        grads["mlp_W2"] = c["a1"].T @ dz2
        grads["mlp_b2"] = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.mlp_W2.T
        dz1 = da1 * (c["z1"] > 0.0)
        grads["mlp_W1"] = c["concat"].T @ dz1
        grads["mlp_b1"] = np.sum(dz1, axis=0, keepdims=True)

        dconcat = dz1 @ self.mlp_W1.T
        cat_dim = self.num_cat * self.d_embed
        dcat_flat = dconcat[:, :cat_dim]
        dnum_norm = dconcat[:, cat_dim:]

        dnum, cont_ln_grads = self.cont_ln.backward(dnum_norm)
        grads["cont_ln_gamma"] = cont_ln_grads["gamma"]
        grads["cont_ln_beta"] = cont_ln_grads["beta"]

        dh_seq = dcat_flat.reshape(B, self.num_cat, self.d_embed)
        for b_idx in reversed(range(self.num_blocks)):
            dh_seq, b_grads = self.blocks[b_idx].backward(dh_seq)
            for k, v in b_grads.items():
                grads[f"b{b_idx}_{k}"] = v

        # Embedding gradients
        x_cat = c["x_cat"]
        for i in range(self.num_cat):
            d_emb = np.zeros_like(self.embeddings[i])
            np.add.at(d_emb, x_cat[:, i], dh_seq[:, i, :])
            grads[f"emb_{i}"] = d_emb

        return grads

    @staticmethod
    def weighted_bce_loss(
        y_true: np.ndarray, probs: np.ndarray, pos_weight: float
    ) -> float:
        eps = 1e-7
        p = np.clip(probs, eps, 1.0 - eps)
        y = y_true.astype(np.float64)
        loss = -(pos_weight * y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        return float(np.mean(loss))

    def fit(
        self,
        x_cat_train: np.ndarray,
        x_num_train: np.ndarray,
        y_train: np.ndarray,
        x_cat_val: np.ndarray,
        x_num_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 25,
        batch_size: int = 256,
        lr: float = 3e-3,
        patience: int = 6,
        seed: int = 42,
    ) -> list[dict]:
        """Train with Adam optimizer, weighted BCE loss, and early stopping on val PR-AUC."""
        rng = np.random.default_rng(seed)
        n_pos = max(1, int(np.sum(y_train == 1)))
        n_neg = max(1, int(np.sum(y_train == 0)))
        # Balanced pos_weight (moderated with sqrt/cap so probabilities remain well-calibrated)
        pos_weight = float(min(np.sqrt(n_neg / n_pos) * 1.6, 12.0))

        params = self._named_params()
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        best_val_prauc = -1.0
        best_weights = {k: val.copy() for k, val in params.items()}
        wait = 0
        self.history = []

        n_train = len(y_train)
        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_train)
            epoch_losses = []

            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                probs = self.forward(x_cat_train[idx], x_num_train[idx])
                loss = self.weighted_bce_loss(y_train[idx], probs, pos_weight)
                epoch_losses.append(loss)

                grads = self.backward(y_train[idx], pos_weight)
                step += 1
                for k, param in params.items():
                    g = np.clip(grads[k], -5.0, 5.0)
                    m[k] = beta1 * m[k] + (1.0 - beta1) * g
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                    m_hat = m[k] / (1.0 - beta1**step)
                    v_hat = v[k] / (1.0 - beta2**step)
                    param -= lr * m_hat / (np.sqrt(v_hat) + eps)

            val_probs = self.predict_proba(x_cat_val, x_num_val)
            val_loss = self.weighted_bce_loss(y_val, val_probs, pos_weight)
            val_prauc = float(average_precision_score(y_val, val_probs))
            train_loss = float(np.mean(epoch_losses))

            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_pr_auc": round(val_prauc, 4),
                }
            )

            if val_prauc > best_val_prauc + 1e-4:
                best_val_prauc = val_prauc
                best_weights = {k: val.copy() for k, val in params.items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        # Restore best weights
        for k, param in params.items():
            param[:] = best_weights[k]
        return self.history

    def predict_proba(self, x_cat: np.ndarray, x_num: np.ndarray) -> np.ndarray:
        return self.forward(x_cat, x_num)

    def predict_with_attention(
        self, x_cat: np.ndarray, x_num: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return fraud probabilities and mean attention matrix across heads from last block."""
        probs = self.forward(x_cat, x_num)
        attn = self.blocks[-1].last_attn_weights  # (B, H, S, S)
        assert attn is not None
        mean_attn = np.mean(attn, axis=1)  # (B, S, S)
        return probs, mean_attn
