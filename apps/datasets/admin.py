
from django.contrib import admin
from .models import ECGDataset


@admin.register(ECGDataset)
class ECGDatasetAdmin(admin.ModelAdmin):
    list_display = (
        "name",
        "source",
        "sampling_rate",
        "num_records",
        "is_active",
        "created_at",
    )

    list_filter = ("source", "is_active")
    search_fields = ("name", "description")
    readonly_fields = ("created_at", "updated_at")
    prepopulated_fields = {"slug": ("name",)}
