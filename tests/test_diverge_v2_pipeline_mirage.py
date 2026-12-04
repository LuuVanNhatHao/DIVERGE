"""M14/M18/M20-M24/M26: bounded MiRAGeNews schema integration."""
from diverge_v2_pipeline_case import BaseCase,pipeline

class MiragePipelineTests(BaseCase):
    def test_M24_mirage_end_to_end(self):pipeline(self,'mirage_news')
