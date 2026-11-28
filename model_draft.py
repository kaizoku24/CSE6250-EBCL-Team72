import torch
from torch import nn
from pyhealth.models import BaseModel


class EBCL(BaseModel):

    def __init__(
        self,
        dataset,
        n_variable=370,
        n_cat_value=1,
        embed_size=32,
        seq_len=512,
        dim_feedforward=128,
        nhead=4,
        num_layers=2,
        dropout=0.5,
    ):
        super().__init__(dataset=dataset)

        self.seq_len = seq_len

        # 1. Observation embedding layers
        self.date_embedder = nn.Linear(1, embed_size)
        self.cont_value_embedder = nn.Linear(1, embed_size)

        self.cat_value_embedder = nn.Embedding(
            n_cat_value, embed_size
        )

        self.variable_embedder = nn.Embedding(
            n_variable, embed_size
        )

        # 2. Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # 3. Feed-forward attention aggregation
        self.attention = nn.Linear(embed_size, 1)

        # 4. Binary LOS classification
        self.classifier = nn.Linear(embed_size, 1)

    def get_embedding(self, batch, categorical):

        device = self.variable_embedder.weight.device

        date = torch.as_tensor(
            batch["date"], dtype=torch.float32, device=device
        )

        variable = torch.as_tensor(
            batch["variable"], dtype=torch.long, device=device
        )

        date_emb = self.date_embedder(date.unsqueeze(-1))
        var_emb = self.variable_embedder(variable)

        if categorical:
            value = torch.as_tensor(
                batch["value"], dtype=torch.long, device=device
            )
            val_emb = self.cat_value_embedder(value)
        else:
            value = torch.as_tensor(
                batch["value"], dtype=torch.float32, device=device
            )
            val_emb = self.cont_value_embedder(
                value.unsqueeze(-1)
            )

        # Combine time, variable and value embeddings
        embedding = date_emb + var_emb + val_emb

        return embedding

    def embed(self, batch):

        sequences = []

        for patient in batch:

            cont_emb = self.get_embedding(
                patient["cont"], categorical=False
            )

            cat_emb = self.get_embedding(
                patient["cat"], categorical=True
            )

            embedding = torch.cat(
                [cont_emb, cat_emb], dim=0
            )

            sequences.append(embedding)

        lengths = torch.tensor(
            [len(x) for x in sequences],
            device=sequences[0].device,
        )

        if (lengths == 0).any():
            raise ValueError("Empty observation sequence")

        if (lengths > self.seq_len).any():
            raise ValueError("Sequence exceeds maximum length")

        src = nn.utils.rnn.pad_sequence(
            sequences, batch_first=True
        )

        # True indicates a padded observation
        padding_mask = (
            torch.arange(src.shape[1], device=src.device)
            >= lengths.unsqueeze(1)
        )

        return src, padding_mask

    # def forward(self, **kwargs):

    #     # Only observations before the index event
    #     src, padding_mask = self.embed(kwargs["pre"])
    def encode(self, batch):

    # Embed observations
        src, padding_mask = self.embed(batch)

        # Transformer encoding
        encoded = self.encoder(
            src,
            src_key_padding_mask=padding_mask,
        )

        # Feed-forward attention aggregation
        scores = torch.tanh(
            self.attention(encoded)
        ).squeeze(-1)

        scores = scores.masked_fill(
            padding_mask, float("-inf")
        )

        weights = torch.softmax(scores, dim=1)

        patient_embedding = torch.sum(
            encoded * weights.unsqueeze(-1),
            dim=1,
        )
        
        return patient_embedding
    
    def forward(self, **kwargs):

        patient_embedding = self.encode(kwargs["pre"])

        # Binary classification
        logits = self.classifier(patient_embedding)    

        # Binary classification
        logits = self.classifier(patient_embedding)

        y_true = torch.as_tensor(
            kwargs["label"],
            dtype=torch.float32,
            device=logits.device,
        ).reshape(-1, 1)

        # Reuse PyHealth's loss function
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_true)

        return {
            "loss": loss,
            "y_prob": torch.sigmoid(logits),
            "y_true": y_true,
            "logit": logits,
        }