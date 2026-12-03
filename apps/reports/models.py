from django.db import models

# Create your models here.

from django.db import models


class Experiment(models.Model):

    name = models.CharField(max_length=200)

    model_version = models.ForeignKey(
        "detection.ModelVersion",
        on_delete=models.PROTECT,
        related_name="experiments"
    )

    dataset_split = models.JSONField(default=dict, blank=True)

    hyperparameters = models.JSONField(default=dict, blank=True)

    metrics = models.JSONField(default=dict, blank=True)

    notes = models.TextField(blank=True)

    started_at = models.DateTimeField(null=True, blank=True)

    completed_at = models.DateTimeField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name
