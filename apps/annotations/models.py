
from django.conf import settings
from django.db import models


class Annotation(models.Model):

    class LabelSource(models.TextChoices):
        ORIGINAL = "ORIGINAL", "Original Dataset"
        MANUAL = "MANUAL", "Manual Annotation"
        REVIEWED = "REVIEWED", "Reviewed Annotation"

    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        APPROVED = "APPROVED", "Approved"
        REJECTED = "REJECTED", "Rejected"

    segment = models.ForeignKey(
        "recordings.ECGSegment",
        on_delete=models.CASCADE,
        related_name="annotations"
    )

    label = models.CharField(max_length=50)

    label_source = models.CharField(
        max_length=20,
        choices=LabelSource.choices,
        default=LabelSource.MANUAL
    )

    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING
    )

    annotator = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="ecg_annotations"
    )

    notes = models.TextField(blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.segment} - {self.label}"
