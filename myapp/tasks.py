from celery import shared_task
from django.core.management import call_command
from django.contrib.auth import get_user_model
from .services import update_forecast_probs_for_user

@shared_task
def fetch_weather():
    call_command("fetch_weather2") 

@shared_task
def train_xgb_weekly():
    from .XGB import train_xgb_weekly_full   # import wewnątrz, by uniknąć cykli
    for uid in get_user_model().objects.values_list("id", flat=True):
        train_xgb_weekly_full(uid)

# 3) Codzienny fine-tune XGB na ostatnich 30 dniach
@shared_task
def finetune_all_users_xgb_daily():
    from .XGB import train_xgb_daily_30d
    for uid in get_user_model().objects.values_list("id", flat=True):
        train_xgb_daily_30d(uid)

@shared_task                     
def update_forecast_probs_all_users():
    total = 0
    for uid in get_user_model().objects.values_list("id", flat=True):
        total += update_forecast_probs_for_user(uid)
    return total
