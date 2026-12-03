
from django.contrib import admin
from .models import ECGRecord, ECGSegment


class ECGSegmentInline(admin.TabularInline):
    model = ECGSegment
    extra = 0


@admin.register(ECGRecord)
class ECGRecordAdmin(admin.ModelAdmin):
    list_display = (
        "record_id",
        "dataset",
        "sampling_rate",
        "duration_seconds",
        "num_channels",
        "status",
    )

    list_filter = ("dataset", "status", "file_format")
    search_fields = ("record_id", "patient_code")
    inlines = [ECGSegmentInline]


@admin.register(ECGSegment)
class ECGSegmentAdmin(admin.ModelAdmin):
    list_display = (
        "record",
        "segment_type",
        "start_sample",
        "end_sample",
        "created_at",
    )

    list_filter = ("segment_type",)
    search_fields = ("record__record_id",)
