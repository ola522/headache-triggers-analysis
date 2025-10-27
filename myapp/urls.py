from django.urls import path
from django.contrib.auth import views as auth_views
from . import views

urlpatterns = [
    path("", views.landing, name="landing"),
    path("home/", views.home, name="home"),
    path("newdata", views.newdata, name = "newdata"),
    path("history", views.history, name = "history"),
    path("stats/", views.stats, name="stats"),
    path("register/", views.register, name="register"),
    path("login/",    auth_views.LoginView.as_view(
           template_name="login.html"),                name="login"),
    path("logout/",   auth_views.LogoutView.as_view(
           next_page="login"),                         name="logout"),
]

