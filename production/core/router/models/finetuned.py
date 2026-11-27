"""Fine-tuned encoder router: the MiniLM encoder itself learns what makes a prompt hard.

Until now the encoder was FROZEN: it turned text into 384 numbers once, and a separate
model (LightGBM) learned on top. Here the encoder's own weights are trained on the
failure labels, with one shared encoder and two outputs:

    model = FineTunedRouter().fit(texts, y)     # y: (n, 2) of 0/1 = [small fails, mid fails]
    model.predict_proba(texts)                  # (n, 2) chances, same column order as y
"""

import copy
import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # same encoder as the frozen version


class _Net(nn.Module):
    """Encoder -> average the word vectors -> small layer that outputs two scores."""

    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, 2)  # [small fails, mid fails]

    def forward(self, input_ids, attention_mask, **_ignored):
        words = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        keep = attention_mask.unsqueeze(-1).to(words.dtype)  # ignore padding when averaging
        pooled = (words * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        return self.head(self.dropout(pooled))  # raw scores (logits), not yet probabilities


class FineTunedRouter:
    def __init__(self, model_name=MODEL_NAME, max_length=256, epochs=5, batch_size=32,
                 lr=2e-5, head_lr=1e-3, patience=2, val_fraction=0.1, seed=42, device=None, verbose=True):
        self.model_name, self.max_length = model_name, max_length
        self.epochs, self.batch_size = epochs, batch_size
        self.lr, self.head_lr = lr, head_lr          # the encoder moves gently; the new head moves faster
        self.patience, self.val_fraction, self.seed = patience, val_fraction, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose

    def _encode(self, texts):
        batch = self.tokenizer(list(texts), padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt")
        return {k: v.to(self.device) for k, v in batch.items()}

    @torch.no_grad()
    def _logits(self, texts, batch_size=128):
        self.net.eval()
        texts = list(texts)
        out = [self.net(**self._encode(texts[i:i + batch_size])).float().cpu().numpy()
               for i in range(0, len(texts), batch_size)]
        return np.concatenate(out) if out else np.zeros((0, 2), dtype=np.float32)

    def fit(self, texts, y):
        texts, y = list(texts), np.asarray(y, dtype=np.float32)
        # Hold back part of the TRAINING data to know when to stop (cal and test stay untouched).
        strata = (y[:, 0] * 2 + y[:, 1]).astype(int)
        fit_idx, val_idx = train_test_split(np.arange(len(texts)), test_size=self.val_fraction,
                                            stratify=strata, random_state=self.seed)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.net = _Net(self.model_name).to(self.device)
        optimizer = torch.optim.AdamW(
            [{"params": self.net.encoder.parameters(), "lr": self.lr},
             {"params": self.net.head.parameters(), "lr": self.head_lr}],
            weight_decay=0.01,
        )
        total_steps = self.epochs * math.ceil(len(fit_idx) / self.batch_size)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
        loss_fn = nn.BCEWithLogitsLoss()  # one yes/no loss per output, averaged

        val_texts, val_y = [texts[i] for i in val_idx], y[val_idx]
        best_loss, best_state, bad_epochs, self.history_ = math.inf, None, 0, []
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            order = rng.permutation(fit_idx)
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                scores = self.net(**self._encode([texts[i] for i in idx]))
                loss = loss_fn(scores, torch.tensor(y[idx], device=self.device))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)  # avoid one wild update
                optimizer.step()
                scheduler.step()

            val_logits = self._logits(val_texts)
            val_loss = loss_fn(torch.tensor(val_logits), torch.tensor(val_y)).item()
            val_probs = 1.0 / (1.0 + np.exp(-val_logits))
            record = {"epoch": epoch, "val_loss": val_loss,
                      "val_auc_small": float(roc_auc_score(val_y[:, 0], val_probs[:, 0])),
                      "val_auc_mid": float(roc_auc_score(val_y[:, 1], val_probs[:, 1]))}
            self.history_.append(record)
            if self.verbose:
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in record.items()})

            if val_loss < best_loss - 1e-4:
                best_loss, bad_epochs = val_loss, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.net.state_dict().items()})
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:  # no improvement for a while: stop early
                    break

        self.net.load_state_dict(best_state)  # keep the best version, not the last
        return self

    def predict_proba(self, texts):
        """(n, 2) failure chances: column 0 = small fails, column 1 = mid fails."""
        return 1.0 / (1.0 + np.exp(-self._logits(texts)))
