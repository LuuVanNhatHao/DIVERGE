"""M14/M18/M20-M24/M26: bounded MM-Health original/original clean integration."""
from diverge_v2_pipeline_case import BaseCase,pipeline

class HealthPipelineTests(BaseCase):
    def test_M24_health_end_to_end(self):pipeline(self,'mm_health')
