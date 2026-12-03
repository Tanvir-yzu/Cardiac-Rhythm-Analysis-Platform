
from django.conf import settings
from django.db import models
from django.db.models import Q, F


class ECGRecord(models.Model):

    class FileFormat(models.TextChoices):
        WFDB = "WFDB", "WFDB"
        CSV = "CSV", "CSV"
        EDF = "EDF", "EDF"
        OTHER = "OTHER", "Other"

    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        PROCESSED = "PROCESSED", "Processed"
        FAILED = "FAILED", "Failed"

    dataset = models.ForeignKey(
        "datasets.ECGDataset",
        on_delete=models.PROTECT,
        related_name="records"
    )

    record_id = models.CharField(max_length=100)

    # Use a pseudonymous identifier, not a patient's real identity.
    patient_code = models.CharField(
        max_length=100,
        blank=True,
        db_index=True
    )

    sampling_rate = models.PositiveIntegerField(
        help_text="Sampling frequency in Hz"
    )

    duration_seconds = models.PositiveIntegerField(default=0)
    num_samples = models.PositiveBigIntegerField(default=0)
    num_channels = models.PositiveSmallIntegerField(default=1)

    lead_names = models.JSONField(default=list, blank=True)

    file_format = models.CharField(
        max_length=10,
        choices=FileFormat.choices,
        default=FileFormat.WFDB
    )

    # Paths relative to the project root, for example:
    # data/raw/mitdb/100.dat
    signal_path = models.CharField(max_length=500, blank=True)

    # Original WFDB annotation path, if available.
    annotation_path = models.CharField(max_length=500, blank=True)

    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING
    )

    notes = models.TextField(blank=True)

    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="uploaded_ecg_records"
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["record_id"]

        constraints = [
            models.UniqueConstraint(
                fields=["dataset", "record_id"],
                name="unique_record_per_dataset"
            ),
            models.CheckConstraint(
                condition=Q(sampling_rate__gt=0),
                name="record_sampling_rate_positive"
            ),
            models.CheckConstraint(
                condition=Q(num_channels__gt=0),
                name="record_channels_positive"
            ),
        ]

    def __str__(self):
        return f"{self.dataset.name} - {self.record_id}"


class ECGSegment(models.Model):

    class SegmentType(models.TextChoices):
        BEAT = "BEAT", "Heartbeat"
        RHYTHM = "RHYTHM", "Rhythm"
        WINDOW = "WINDOW", "General Window"

    record = models.ForeignKey(
        ECGRecord,
        on_delete=models.CASCADE,
        related_name="segments"
    )

    segment_type = models.CharField(
        max_length=10,
        choices=SegmentType.choices,
        default=SegmentType.BEAT
    )

    start_sample = models.PositiveBigIntegerField()
    end_sample = models.PositiveBigIntegerField()

    description = models.TextField(blank=True)

    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="created_ecg_segments"
    )

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["record", "start_sample"]

        constraints = [
            models.CheckConstraint(
                condition=Q(end_sample__gt=F("start_sample")),
                name="segment_end_after_start"
            ),
        ]

    def clean(self):
        from django.core.exceptions import ValidationError

        if self.record_id and self.end_sample > self.record.num_samples:
            raise ValidationError(
                {"end_sample": "Segment exceeds the recording length."}
            )

    @property
    def duration_samples(self):
        return self.end_sample - self.start_sample

    @property
    def duration_seconds(self):
        if self.record.sampling_rate:
            return self.duration_samples / self.record.sampling_rate
        return 0

    def __str__(self):
        return (
            f"{self.record.record_id}: "
            f"{self.start_sample}-{self.end_sample}"
        )
