from django.core.management.base import BaseCommand
from myapp.XGB import train_xgb_global_root

class Command(BaseCommand):
    help = "Pre-trains global XGB model on ROOT_USER data"

    def handle(self, *args, **kwargs):
        path = train_xgb_global_root()
        self.stdout.write(self.style.SUCCESS(f"Saved XGB_GLOBAL → {path}"))