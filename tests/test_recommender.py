import io
import unittest
from pathlib import Path

from recommender import Hotel, cosine_similarity, load_hotels, normalize_country, recommend, tokenize


class RecommendationTests(unittest.TestCase):
    def setUp(self):
        self.hotels = [
            Hotel("Business", "London UK", "United Kingdom", "business wifi", 8.0),
            Hotel("Family", "Bath UK", "United Kingdom", "family breakfast parking", 9.0),
            Hotel("Other", "Paris France", "France", "business wifi", 10.0),
            Hotel("Business", "London UK", "United Kingdom", "business wifi", 8.5),
        ]

    def test_cosine(self):
        self.assertAlmostEqual(cosine_similarity(tokenize("business wifi"), tokenize("business wifi")), 1.0)
        self.assertEqual(cosine_similarity(tokenize("business"), tokenize("beach")), 0.0)

    def test_country_aliases(self):
        self.assertEqual(normalize_country(" UK "), "United Kingdom")
        self.assertEqual(normalize_country("the Netherlands"), "Netherlands")

    def test_content_match_beats_rating_and_filters_country(self):
        results = recommend(self.hotels, "UK", "business wifi")
        self.assertEqual([r.hotel.name for r in results], ["Business", "Family"])
        self.assertEqual(results[0].hotel.rating, 8.5)

    def test_empty_preferences_rank_by_rating(self):
        self.assertEqual(recommend(self.hotels, "United Kingdom")[0].hotel.name, "Family")

    def test_limit_and_empty_country(self):
        self.assertEqual(len(recommend(self.hotels, "UK", limit=1)), 1)
        self.assertEqual(recommend(self.hotels, "Italy"), [])
        with self.assertRaises(ValueError):
            recommend(self.hotels, "UK", limit=0)

    def test_csv_derives_country_and_parses_list_tags(self):
        data = "Hotel_Name,Hotel_Address,Tags,Average_Score\nDemo,London United Kingdom,\"['business', 'wifi']\",8.5\n"
        hotel = load_hotels(io.StringIO(data))[0]
        self.assertEqual(hotel.country, "United Kingdom")
        self.assertEqual(hotel.tags, "business wifi")

    def test_invalid_csv_and_ratings(self):
        with self.assertRaises(ValueError):
            load_hotels(io.StringIO("Hotel_Name\nDemo\n"))
        data = "Hotel_Name,Hotel_Address,Country,Tags,Average_Score\nBad,London UK,UK,wifi,11\nGood,Paris France,France,spa,8\n"
        self.assertEqual([hotel.name for hotel in load_hotels(io.StringIO(data))], ["Good"])

    def test_sample_data(self):
        path = Path(__file__).resolve().parents[1] / "data" / "sample_hotels.csv"
        with path.open(encoding="utf-8", newline="") as source:
            hotels = load_hotels(source)
        self.assertEqual(len(hotels), 20)
        self.assertEqual(len({hotel.country for hotel in hotels}), 4)


if __name__ == "__main__":
    unittest.main()
