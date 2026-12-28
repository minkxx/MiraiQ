"""Compatibility for applications using the original cache API."""

from miraiq.data.store import DataStore


class CacheManager(DataStore):
    def load_media_catalog(self, username=None):
        return self.catalog().recommendations()

    def save_media_catalog(self, username, media_list):
        self.replace_candidates(media_list)

    def global_catalog_exists(self):
        return bool(self.catalog().candidates)

    def clear_global_catalog(self):
        self.replace_candidates([])
