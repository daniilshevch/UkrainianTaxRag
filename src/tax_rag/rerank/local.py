"""A reranker model that runs on this computer. Needs the optional group `rerank`."""

from collections.abc import Sequence

# Set explicitly: models may cut longer input without an error. The largest pair of our
# texts has 853 tokens for the laws and 603 for UNLP.
MAX_TOKENS = 1024
BATCH_SIZE = 10


class CrossEncoderScorer:
    """Scores are raw outputs of the model: only their order has a meaning."""

    def __init__(self, model: str, revision: str) -> None:
        # Imported here, so the rest of the project works without these large libraries.
        import torch
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            model,
            revision=revision,
            trust_remote_code=False,  # Never run code from the page of the model
            max_length=MAX_TOKENS,
            model_kwargs={"dtype": torch.bfloat16},  # Twice as fast, the same order
            activation_fn=torch.nn.Identity(),
        )

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        scores = self._model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
        return [float(score) for score in scores]
