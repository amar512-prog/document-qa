from celery import Celery

from app.core.config import get_settings


settings = get_settings()

celery_app = Celery(
    "smart_document_qa",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.worker.tasks"],
)

celery_app.conf.task_track_started = True
celery_app.conf.result_expires = 3600
