
from django.db import models


class ModelVersion(models.Model):

    class Architecture(models.TextChoices):
        CNN = "CNN", "1D-CNN"
        LSTM = "LSTM", "LSTM"
        TRANSFORMER = "TRANSFORMER", "Transformer"

    name = models.CharField(max_length=150)

    architecture = models.CharField(
        max_length=20,
        choices=Architecture.choices
    )

    version = models.CharField(max_length=50)

    weights_path = models.CharField(max_length=500)

    metrics = models.JSONField(default=dict, blank=True)

    is_active = models.BooleanField(default=False)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["name", "version"],
                name="unique_model_version"
            )
        ]

    def __str__(self):
        return f"{self.name} v{self.version}"


class Prediction(models.Model):

    segment = models.ForeignKey(
        "recordings.ECGSegment",
        on_delete=models.CASCADE,
        related_name="predictions"
    )

    model_version = models.ForeignKey(
        ModelVersion,
        on_delete=models.PROTECT,
        related_name="predictions"
    )

    predicted_label = models.CharField(max_length=50)

    confidence = models.FloatField(
        null=True,
        blank=True
    )

    probabilities = models.JSONField(default=dict, blank=True)

    inference_time_ms = models.FloatField(
        null=True,
        blank=True
    )

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.segment} - {self.predicted_label}"
