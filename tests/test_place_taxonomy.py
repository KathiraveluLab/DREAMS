"""Tests for the graded place-type and language hierarchies (place_taxonomy)."""

import pytest

from dreams_app.core.extra.place_categories import CATEGORY_MAPPING
from dreams_app.core.extra.place_taxonomy import (
    language_family_similarity,
    place_path,
    taxonomic_place_proximity,
    wu_palmer,
)
from dreams_app.core.extra.proximity_calculator import (
    categorical_proximity,
    composite_proximity,
)


class TestPlaceHierarchy:
    def test_every_classifier_label_has_a_path_under_its_category(self):
        for label, category in CATEGORY_MAPPING.items():
            path = place_path(label)
            assert path is not None, label
            assert path[0] == category
            assert path[-1] == label

    def test_indoor_and_outdoor_labels_share_a_place_type(self):
        assert place_path('church/indoor')[:2] == place_path('church/outdoor')[:2]

    def test_lookup_is_case_and_space_insensitive(self):
        assert place_path(' Faith Community ') == ('faith_community',)
        assert place_path('Coffee Shop') == place_path('coffee_shop')


class TestTaxonomicPlaceProximity:
    @pytest.mark.parametrize('a, b', [
        ('church', 'church'), ('hospital', 'hospital'), ('restaurant', 'restaurant'),
        ('hospital', 'clinic'), ('church', 'temple'), ('restaurant', 'cafe'),
        ('church', 'restaurant'), ('hospital', 'park'), ('school', 'museum'),
    ])
    def test_agrees_with_categorical_proximity_on_its_known_pairs(self, a, b):
        assert taxonomic_place_proximity(a, b) == categorical_proximity(a, b)

    def test_grades_pairs_the_pairwise_table_scores_zero(self):
        assert categorical_proximity('church', 'mosque') == 0.0
        assert taxonomic_place_proximity('church', 'mosque') == 0.5
        assert taxonomic_place_proximity('park', 'beach') == 0.5
        assert taxonomic_place_proximity('church', 'beach') == 0.0

    def test_specific_label_is_closer_to_its_own_type_than_to_a_sibling(self):
        own = taxonomic_place_proximity('church/indoor', 'church')
        sibling = taxonomic_place_proximity('church/indoor', 'mosque')
        assert own > sibling > 0.0

    def test_scene_category_compares_with_types_inside_it(self):
        assert taxonomic_place_proximity('faith_community', 'church') == pytest.approx(2 / 3)
        assert taxonomic_place_proximity('faith_community', 'park') == 0.0

    def test_symmetric(self):
        pairs = [('church/indoor', 'mosque'), ('faith_community', 'hospital'), ('cafe', 'bar')]
        for a, b in pairs:
            assert taxonomic_place_proximity(a, b) == taxonomic_place_proximity(b, a)

    def test_unknown_types_fall_back_to_exact_match(self):
        assert taxonomic_place_proximity('spaceport', 'Spaceport') == 1.0
        assert taxonomic_place_proximity('spaceport', 'church') == 0.0

    @pytest.mark.parametrize('a, b', [('', 'church'), ('church', None), (None, None)])
    def test_missing_values_score_zero(self, a, b):
        assert taxonomic_place_proximity(a, b) == 0.0


class TestLanguageFamilySimilarity:
    def test_same_language_by_name_or_code(self):
        assert language_family_similarity('Portuguese', 'pt') == 1.0

    def test_same_branch_beats_same_family_beats_unrelated(self):
        romance = language_family_similarity('portuguese', 'spanish')
        indo_european = language_family_similarity('portuguese', 'english')
        unrelated = language_family_similarity('portuguese', 'tamil')
        assert romance == pytest.approx(2 / 3)
        assert indo_european == pytest.approx(1 / 3)
        assert unrelated == 0.0

    def test_unknown_languages_fall_back_to_exact_match(self):
        assert language_family_similarity('klingon', 'Klingon') == 1.0
        assert language_family_similarity('klingon', 'english') == 0.0


def test_wu_palmer_bounds():
    assert wu_palmer(('a', 'b'), ('a', 'b')) == 1.0
    assert wu_palmer(('a',), ('b',)) == 0.0


class TestCompositeProximityGraded:
    p_church = {'type': 'church', 'language': 'portuguese'}
    p_mosque = {'type': 'mosque', 'language': 'spanish'}

    def test_default_behaviour_is_unchanged(self):
        assert composite_proximity(self.p_church, self.p_mosque) == 0.0

    def test_graded_uses_the_hierarchies(self):
        # cat 0.5 (weight 0.4) and ling 2/3 (weight 0.15), renormalised over 0.55
        expected = (0.4 * 0.5 + 0.15 * (2 / 3)) / 0.55
        assert composite_proximity(self.p_church, self.p_mosque, graded=True) == pytest.approx(expected)

    def test_graded_identical_places_still_score_one(self):
        assert composite_proximity(self.p_church, dict(self.p_church), graded=True) == 1.0
