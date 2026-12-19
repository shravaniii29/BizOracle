"""What the application holds while it runs: the verified dataset, the dashboard service, the database and store,
the Analyst service and the saved ML outputs. Startup never crashes on missing data, an unreachable database, a
missing LLM key or untrained models: each part reports its own state (/api/health, or 503 model_unavailable on the
ML endpoints), and only the endpoints that need it answer 503."""

import logging
from pathlib import Path

from backend.app.services.dashboard import DashboardService

log = logging.getLogger("bizoracle.api")


def default_client_factory():
    """The CP 3.4 chat client (Groq, with the P2-B rate governor). Raises LLMConfigError when not configured."""
    from agents.llm import load_settings, make_chat_client
    return make_chat_client(load_settings())


class AppState:
    def __init__(self, settings, *, dataset=None, database=None, chat_client_factory=None, load_data=True,
                 ml_artifacts_dir=None):
        self.settings = settings
        self.ml_artifacts_dir = ml_artifacts_dir
        self.ml = None
        self.ml_error = None
        self.dataset, self.database = dataset, database
        self.client_factory = chat_client_factory or default_client_factory
        self.load_data = load_data
        self.dashboard = self.store = self.analyst = None
        self.data_error = self.database_error = None

    def startup(self) -> None:
        self._start_data()
        self._start_database()
        if self.dataset is not None and self.store is not None:
            from backend.app.services.analyst import AnalystService
            self.analyst = AnalystService(self.dataset, self.store, self.client_factory,
                                          max_live=self.settings.max_live_conversations)
        self._start_ml()

    def _start_data(self) -> None:
        if self.dataset is None and self.load_data:
            from analytics.data import AnalyticsInputError, load_dataset
            try:
                self.dataset = load_dataset(self.settings.business_id)
            except AnalyticsInputError as error:
                self.data_error = f"The dataset is not available: {str(error)[:300]}"
                log.warning("dataset not loaded: %s", type(error).__name__)
            except Exception as error:                   # noqa: BLE001 - the API still starts and reports it
                self.data_error = f"The dataset could not be loaded ({type(error).__name__})"
                log.exception("dataset could not be loaded")
        if self.dataset is not None:
            try:
                self.dashboard = DashboardService(self.dataset)
            except Exception as error:                   # noqa: BLE001
                self.data_error = f"The analytics tools could not start ({type(error).__name__})"
                log.exception("dashboard service could not start")
        elif self.data_error is None:
            self.data_error = "The dataset is not loaded"

    def _start_ml(self) -> None:
        """The saved ML outputs (ml/artifacts/<business>), checked against the loaded dataset's fingerprint."""
        from backend.app.services.ml import MLService, MLUnavailable
        if self.dataset is None:
            self.ml_error = "The ML outputs need the dataset, which is not loaded"
            return
        if self.ml_artifacts_dir is not None:
            root = Path(self.ml_artifacts_dir)
        else:
            from core.paths import PROJECT_ROOT
            root = PROJECT_ROOT / "ml" / "artifacts"
        try:
            self.ml = MLService(root / self.settings.business_id, self.dataset.fingerprint["digest"])
        except MLUnavailable as error:
            self.ml_error = str(error)
            log.warning("ML outputs not loaded: %s", error)
        except Exception as error:                       # noqa: BLE001 - the API still starts; ML endpoints 503
            self.ml_error = f"The ML outputs could not be loaded ({type(error).__name__})"
            log.exception("ML outputs could not be loaded")

    def _start_database(self) -> None:
        from backend.app.db.session import Database
        from backend.app.db.store import SqlConversationStore
        try:
            if self.database is None:
                self.database = Database(self.settings.database_url)
            self.database.create_tables()
            self.store = SqlConversationStore(self.database)
        except Exception as error:                       # noqa: BLE001 - reported in health; analyst endpoints 503
            self.database_error = f"The database is not available ({type(error).__name__})"
            log.error("database not available: %s", type(error).__name__)

    def shutdown(self) -> None:
        if self.analyst is not None:
            try:
                self.analyst.close()
            except Exception:                            # noqa: BLE001
                log.exception("closing the chat client failed")
        if self.database is not None:
            try:
                self.database.dispose()
            except Exception:                            # noqa: BLE001
                log.exception("closing the database failed")
