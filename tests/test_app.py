import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class AppSmokeTests(unittest.TestCase):
    def test_demo_app_runs_and_recommends(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
        self.assertEqual(len(app.exception), 0)
        app.selectbox[0].select("France").run()
        app.multiselect[0].set_value(["Beach"]).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Recommendations in France" in heading.value for heading in app.subheader))


if __name__ == "__main__":
    unittest.main()
