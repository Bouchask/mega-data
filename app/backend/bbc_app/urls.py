from django.urls import path

from classifier import views


urlpatterns = [
    path("api/health/", views.health, name="health"),
    path("api/models/", views.models, name="models"),
    path("api/predict/", views.predict, name="predict"),
]
