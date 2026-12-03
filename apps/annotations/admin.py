from django.contrib import admin
from .models import Annotation


@admin.register(Annotation)
class AnnotationAdmin(admin.ModelAdmin):
    list_display = (
        "segment",
        "label",
        "label_source",
        "status",
        "annotator",
        "created_at",
    )
    list_filter = ("label_source", "status")
    search_fields = ("label", "notes")