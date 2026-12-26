import io
import logging
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from minio import Minio
from minio.error import MinioException, S3Error
from urllib3 import PoolManager, Retry, Timeout
from urllib3.exceptions import HTTPError

from .config import get_settings
from .errors import ApiError

log = logging.getLogger("plant")


class PhotoStorage:
    def __init__(self, client: Minio, bucket: str):
        self.client, self.bucket = client, bucket

    def _call(self, action):
        try:
            return action()
        except S3Error as e:
            if e.code == "NoSuchKey":
                raise ApiError(404, "not_found", "the file does not exist") from e
            log.error("storage error: %s", e.code)
        except (MinioException, HTTPError, OSError) as e:
            log.error("storage error: %s", type(e).__name__)
        raise ApiError(503, "storage_unavailable", "photo storage is not available, try again later")

    def put(self, key: str, data: bytes, content_type: str) -> None:
        def action():
            if not self.client.bucket_exists(bucket_name=self.bucket):
                self.client.make_bucket(bucket_name=self.bucket)
            self.client.put_object(bucket_name=self.bucket, object_name=key, data=io.BytesIO(data),
                                   length=len(data), content_type=content_type)
        self._call(action)

    def get(self, key: str) -> bytes:
        def action():
            answer = self.client.get_object(bucket_name=self.bucket, object_name=key)
            try:
                return answer.read()
            finally:
                answer.close()
                answer.release_conn()
        return self._call(action)

    def delete(self, *keys: str | None) -> None:
        for key in filter(None, keys):
            self._call(lambda: self.client.remove_object(bucket_name=self.bucket, object_name=key))


@lru_cache
def get_storage() -> PhotoStorage:
    s = get_settings()
    http = PoolManager(timeout=Timeout(connect=3, read=10), retries=Retry(total=1))
    client = Minio(endpoint=s.minio_endpoint, access_key=s.minio_access_key,
                   secret_key=s.minio_secret_key, secure=False, http_client=http)
    return PhotoStorage(client, s.minio_bucket)


Storage = Annotated[PhotoStorage, Depends(get_storage)]
