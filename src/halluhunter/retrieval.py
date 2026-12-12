"""Shared embedding retrieval used by every adaptive strategy."""


class SimilarityMixin:
    def topk_similar(self, entity_name, k=5):
        import torch
        import torch.nn.functional as functional

        if k < 0:
            raise ValueError("k must be nonnegative")
        entity_index = int(self.entity2id[entity_name])
        weight = self.embedding_model.entity_representations[0]._embeddings.weight
        if k == 0:
            return []
        with torch.no_grad():
            similarities = functional.cosine_similarity(
                weight[entity_index].unsqueeze(0), weight, dim=1
            )
            indices = torch.topk(similarities, min(k + 1, len(weight))).indices
            indices = indices[indices != entity_index][:k]
        return [self.id2entity[index.item()] for index in indices]
