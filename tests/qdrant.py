from src.stores.vectorDB import VectorDBProviderFactory
from src.helpers import get_settings

if __name__=="__main__":
    app_settings = get_settings()

    app_settings.VECTOR_DB_BACKEND = "QDRANT"
    vector_db_provider = VectorDBProviderFactory.get_vector_db_provider(app_settings)
    vector_db_provider.create(app_settings.VECTOR_DB_BACKEND)
    