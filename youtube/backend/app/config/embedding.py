import logging 
from sentence_transformers import SentenceTransformer
from app.constant import EMBEDDING_MODEL_NAME, BATCH_SIZE

logger = logging.getLogger(__name__)

class EmbeddingModal:
     """Thin wrapper around SentenceTransformer. Model loads once, lazily."""

     def __init__(self,model:str=EMBEDDING_MODEL_NAME,batch_size:int=BATCH_SIZE):
          self.model_name:str=model
          self.batch_size:int= batch_size
          self._model: SentenceTransformer | None = None


     @property
     def model(self)->SentenceTransformer:
          if self.modal is None:
               logger.info("Loading embedding model %s", self.model_name)
               self._model = SentenceTransformer(self.model_name)
          return self.model


@lru_cache(maxsize=1)
def get_embedding_model():
     return EmbeddingModal()
     





    