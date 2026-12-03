from django.contrib import admin
from .models import ModelVersion, Prediction


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display = ("name", "architecture", "version", "is_active")
    list_filter = ("architecture", "is_active")


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = (
        "segment",
        "model_version",
        "predicted_label",
        "confidence",
        "created_at",
    )
    list_filter = ("model_version",)