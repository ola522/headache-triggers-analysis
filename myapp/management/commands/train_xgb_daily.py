from django.core.management.base import BaseCommand, CommandError
from django.contrib.auth import get_user_model
from myapp.XGB import train_xgb_daily_30d

User = get_user_model()

class Command(BaseCommand):
    help = "Trenuje dzienny model XGB (30 dni okna) dla wskazanego użytkownika lub wszystkich."

    def add_arguments(self, parser):
        parser.add_argument(
            "--user-id",
            type=int,
            help="ID użytkownika, dla którego trenować model (jeśli nie podane, użyj --all-users).",
        )
        parser.add_argument(
            "--all-users",
            action="store_true",
            help="Trenuj dla wszystkich użytkowników.",
        )

    def handle(self, *args, **kwargs):
        user_id = kwargs.get("user_id")
        all_users = kwargs.get("all_users")

        if not user_id and not all_users:
            raise CommandError("Podaj --user-id lub --all-users.")

        if user_id:
            ids = [user_id]
        else:
            ids = list(User.objects.values_list("id", flat=True))

        ok, fail = 0, 0
        for uid in ids:
            try:
                path = train_xgb_daily_30d(uid)
                self.stdout.write(self.style.SUCCESS(f"[uid={uid}] Saved XGB_DAILY30 → {path}"))
                ok += 1
            except Exception as e:
                self.stdout.write(self.style.WARNING(f"[uid={uid}] FAIL: {e}"))
                fail += 1

        self.stdout.write(self.style.SUCCESS(f"Done. OK={ok}, FAIL={fail}"))