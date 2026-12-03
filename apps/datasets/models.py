
from django.conf import settings
from django.db import models
from django.utils.text import slugify


class ECGDataset(models.Model):

    class Source(models.TextChoices):
        MIT_BIH = "MIT-BIH", "MIT-BIH Arrhythmia Database"
        PTB_XL = "PTB-XL", "PTB-XL Database"
        CUSTOM = "CUSTOM", "Custom Dataset"

    name = models.CharField(max_length=200)
    slug = models.SlugField(max_length=220, unique=True, blank=True)

    source = models.CharField(
        max_length=20,
        choices=Source.choices,
        default=Source.CUSTOM
    )

    description = models.TextField(blank=True)
    version = models.CharField(max_length=50, blank=True)
    source_url = models.URLField(blank=True)
    license_info = models.TextField(blank=True)

    sampling_rate = models.PositiveIntegerField(
        null=True,
        blank=True,
        help_text="Sampling frequency in Hz"
    )

    num_records = models.PositiveIntegerField(default=0)

    is_active = models.BooleanField(default=True)

    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="ecg_datasets"
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "ECG Dataset"
        verbose_name_plural = "ECG Datasets"

    def save(self, *args, **kwargs):
        if not self.slug:
            base_slug = slugify(self.name) or "ecg-dataset"
            candidate = base_slug
            counter = 1

            while ECGDataset.objects.filter(slug=candidate).exclude(pk=self.pk).exists():
                counter += 1
                candidate = f"{base_slug}-{counter}"

            self.slug = candidate

        super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.name} ({self.source})"
