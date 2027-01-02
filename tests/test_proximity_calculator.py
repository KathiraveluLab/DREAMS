"""Tests for multi-dimensional proximity calculator.

Implements test cases PC-UT-001 through PC-UT-007 from TEST_PLAN.md.
"""

import pytest
import math
from dreams_app.core.extra.proximity_calculator import (
    categorical_proximity,
    graded_categorical_proximity,
    linguistic_similarity,
    graded_linguistic_similarity,
    cultural_similarity,
    composite_proximity,
    normalize_geographic_distance,
    cluster_places_dbscan,
)


class TestCategoricalProximity:
    """Test Case: PC-UT-002 - Categorical proximity - same type."""
    
    def test_same_type_perfect_match(self):
        """Same place types should return 1.0."""
        assert categorical_proximity('church', 'church') == 1.0
        assert categorical_proximity('hospital', 'hospital') == 1.0
        assert categorical_proximity('restaurant', 'restaurant') == 1.0
    
    def test_related_types_partial_match(self):
        """Related types (hospital/clinic) should return 0.5."""
        # PC-UT-003: Categorical proximity - related types
        assert categorical_proximity('hospital', 'clinic') == 0.5
        assert categorical_proximity('clinic', 'hospital') == 0.5
        assert categorical_proximity('church', 'temple') == 0.5
        assert categorical_proximity('restaurant', 'cafe') == 0.5
    
    def test_unrelated_types_no_match(self):
        """Unrelated types should return 0.0."""
        # PC-UT-004: Categorical proximity - unrelated types
        assert categorical_proximity('church', 'restaurant') == 0.0
        assert categorical_proximity('hospital', 'park') == 0.0
        assert categorical_proximity('school', 'museum') == 0.0
    
    def test_case_insensitive(self):
        """Type matching should be case-insensitive."""
        assert categorical_proximity('Church', 'church') == 1.0
        assert categorical_proximity('HOSPITAL', 'hospital') == 1.0
    
    def test_whitespace_handling(self):
        """Should handle leading/trailing whitespace."""
        assert categorical_proximity(' church ', 'church') == 1.0
        assert categorical_proximity('hospital', ' hospital ') == 1.0
    
    def test_empty_types(self):
        """Empty or None types should return 0.0."""
        assert categorical_proximity('', 'church') == 0.0
        assert categorical_proximity('church', '') == 0.0
        assert categorical_proximity('', '') == 0.0
        assert categorical_proximity(' ', 'church') == 0.0
        assert categorical_proximity(' ', ' ') == 0.0
        assert categorical_proximity('\t', '\t') == 0.0


class TestLinguisticSimilarity:
    """Test Case: PC-UT-005 - Linguistic similarity calculation."""
    
    def test_same_language_perfect_match(self):
        """Same language should return 1.0."""
        assert linguistic_similarity('portuguese', 'portuguese') == 1.0
        assert linguistic_similarity('english', 'english') == 1.0
        assert linguistic_similarity('spanish', 'spanish') == 1.0
    
    def test_different_languages_no_match(self):
        """Different languages should return 0.0."""
        assert linguistic_similarity('english', 'spanish') == 0.0
        assert linguistic_similarity('portuguese', 'french') == 0.0
    
    def test_case_insensitive(self):
        """Language matching should be case-insensitive."""
        assert linguistic_similarity('English', 'english') == 1.0
        assert linguistic_similarity('PORTUGUESE', 'portuguese') == 1.0
    
    def test_whitespace_handling(self):
        """Should handle leading/trailing whitespace."""
        assert linguistic_similarity(' english ', 'english') == 1.0
        assert linguistic_similarity('spanish', ' spanish ') == 1.0
    
    def test_empty_languages(self):
        """Empty or None languages should return 0.0."""
        assert linguistic_similarity('', 'english') == 0.0
        assert linguistic_similarity('english', '') == 0.0
        assert linguistic_similarity('', '') == 0.0
        assert linguistic_similarity(' ', 'english') == 0.0
        assert linguistic_similarity(' ', ' ') == 0.0
        assert linguistic_similarity('\t', '\t') == 0.0


class TestCulturalSimilarity:
    """Test Case: PC-UT-006 - Cultural similarity (Jaccard index)."""
    
    def test_identical_tags_perfect_match(self):
        """Identical tag sets should return 1.0."""
        tags = ['european', 'catholic', 'traditional']
        assert cultural_similarity(tags, tags) == 1.0
        
        tags2 = ['a', 'b', 'c']
        assert cultural_similarity(tags2, tags2) == 1.0
    
    def test_partial_overlap(self):
        """Partial overlap should return correct Jaccard index."""
        # 2 common out of 4 total unique = 0.5
        tags1 = ['european', 'catholic', 'traditional']
        tags2 = ['european', 'traditional', 'historic']
        similarity = cultural_similarity(tags1, tags2)
        assert similarity == pytest.approx(0.5, abs=0.01)
        
        # 1 common out of 3 total unique = 0.333...
        tags3 = ['european', 'catholic']
        tags4 = ['european', 'traditional']
        similarity2 = cultural_similarity(tags3, tags4)
        assert similarity2 == pytest.approx(0.333, abs=0.01)
    
    def test_no_overlap(self):
        """No common tags should return 0.0."""
        tags1 = ['european', 'catholic']
        tags2 = ['asian', 'buddhist']
        assert cultural_similarity(tags1, tags2) == 0.0
    
    def test_empty_tags(self):
        """Empty tag lists should be handled correctly."""
        tags = ['european', 'catholic']
        assert cultural_similarity([], tags) == 0.0
        assert cultural_similarity(tags, []) == 0.0
        assert cultural_similarity([], []) == 1.0  # Both empty = identical
    
    def test_case_insensitive(self):
        """Tag matching should be case-insensitive."""
        tags1 = ['European', 'Catholic']
        tags2 = ['european', 'catholic']
        assert cultural_similarity(tags1, tags2) == 1.0
    
    def test_whitespace_handling(self):
        """Should handle whitespace in tags."""
        tags1 = [' european ', 'catholic']
        tags2 = ['european', ' catholic ']
        assert cultural_similarity(tags1, tags2) == 1.0

    def test_whitespace_only_tags_are_ignored(self):
        """Whitespace-only tags should not count as tags."""
        assert cultural_similarity([' ', 'european'], ['european']) == 1.0


class TestCompositeProximity:
    """Test Case: PC-UT-007 - Composite proximity calculation."""
    
    def test_perfect_match_all_dimensions(self):
        """Perfect match across all dimensions should return 1.0."""
        place1 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian', 'traditional'],
            'geo_proximity': 1.0
        }
        place2 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian', 'traditional'],
            'geo_proximity': 1.0
        }
        
        result = composite_proximity(place1, place2)
        assert result == pytest.approx(1.0, abs=0.01)
    
    def test_weighted_sum_calculation(self):
        """Should calculate weighted sum correctly."""
        # Default weights: α=0.3, β=0.4, γ=0.15, δ=0.15
        place1 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian'],
            'geo_proximity': 1.0
        }
        place2 = {
            'type': 'hospital',  # cat=0.0
            'language': 'spanish',  # ling=0.0
            'cultural_tags': ['medical'],  # cult=0.0
            'geo_proximity': 1.0  # geo=1.0
        }
        
        # Expected: 0.3*1.0 + 0.4*0.0 + 0.15*0.0 + 0.15*0.0 = 0.3
        result = composite_proximity(place1, place2)
        assert result == pytest.approx(0.3, abs=0.01)
    
    def test_custom_weights(self):
        """Should accept custom weight configuration."""
        place1 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.5
        }
        place2 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.5
        }
        
        custom_weights = {'geo': 0.5, 'cat': 0.3, 'ling': 0.1, 'cult': 0.1}
        result = composite_proximity(place1, place2, weights=custom_weights)
        
        # Expected: 0.5*0.5 + 0.3*1.0 + 0.1*1.0 + 0.1*1.0 = 0.75
        assert result == pytest.approx(0.75, abs=0.01)
    
    def test_missing_attributes_default_to_zero(self):
        """Missing attributes should default gracefully."""
        place1 = {'type': 'church'}
        place2 = {'type': 'church'}
        
        # Should not crash, should use defaults
        result = composite_proximity(place1, place2)
        assert 0.0 <= result <= 1.0
    
    def test_partial_match_scenario(self):
        """Real-world scenario with partial matches."""
        place1 = {
            'type': 'hospital',
            'language': 'english',
            'cultural_tags': ['medical', 'modern'],
            'geo_proximity': 0.8
        }
        place2 = {
            'type': 'clinic',  # related, 0.5
            'language': 'english',  # same, 1.0
            'cultural_tags': ['medical', 'community'],  # 1/3 = 0.333
            'geo_proximity': 0.8
        }
        
        # Expected: 0.3*0.8 + 0.4*0.5 + 0.15*1.0 + 0.15*0.333 = 0.64
        result = composite_proximity(place1, place2)
        assert result == pytest.approx(0.64, abs=0.02)

    def test_result_does_not_depend_on_argument_order(self):
        """The score must be the same whichever place is passed first."""
        place1 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.9
        }
        place2 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.1
        }

        assert composite_proximity(place1, place2) == pytest.approx(
            composite_proximity(place2, place1)
        )

    def test_geo_proximity_of_both_places_is_averaged(self):
        """When both places carry geo_proximity, their mean is used."""
        place1 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.9
        }
        place2 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.1
        }

        # Expected: 0.3*0.5 + 0.4*1.0 + 0.15*1.0 + 0.15*1.0 = 0.85
        assert composite_proximity(place1, place2) == pytest.approx(0.85)

    def test_geo_proximity_from_either_place_is_used(self):
        """A single geo_proximity value counts whichever place carries it."""
        with_geo = {'type': 'church', 'geo_proximity': 0.2}
        without_geo = {'type': 'church'}

        assert composite_proximity(with_geo, without_geo) == pytest.approx(
            composite_proximity(without_geo, with_geo)
        )

    def test_only_known_dimensions_are_used(self):
        """PC-EC-003: with only the type known, the type alone decides the score."""
        church = {'type': 'church'}

        assert composite_proximity(church, {'type': 'church'}) == pytest.approx(1.0)
        assert composite_proximity(church, {'type': 'hospital'}) == pytest.approx(0.0)

    def test_places_with_no_information_score_zero(self):
        """Nothing known about either place means no evidence of similarity."""
        assert composite_proximity({}, {}) == 0.0

    def test_weights_are_renormalised_over_known_dimensions(self):
        """Type (0.4) and language (0.15) known: (0.4*1 + 0.15*0) / 0.55."""
        place1 = {'type': 'church', 'language': 'english'}
        place2 = {'type': 'church', 'language': 'spanish'}

        assert composite_proximity(place1, place2) == pytest.approx(0.4 / 0.55)

    def test_dimension_known_for_only_one_place_is_ignored(self):
        """A dimension counts only when both places have it."""
        place1 = {'type': 'church', 'language': 'english'}
        place2 = {'type': 'church'}

        assert composite_proximity(place1, place2) == pytest.approx(1.0)

    def test_empty_cultural_tags_on_both_places_are_ignored(self):
        """Two empty tag lists carry no information, so they do not add similarity."""
        place1 = {'type': 'church', 'language': 'english', 'cultural_tags': []}
        place2 = {'type': 'church', 'language': 'spanish', 'cultural_tags': []}

        # Only type and language count: (0.4*1 + 0.15*0) / 0.55
        assert composite_proximity(place1, place2) == pytest.approx(0.4 / 0.55)

    def test_whitespace_only_values_are_treated_as_missing(self):
        """Whitespace-only attributes carry no information."""
        assert composite_proximity(
            {'type': ' ', 'language': 'english'},
            {'type': '\t', 'language': 'spanish'},
        ) == 0.0
        assert composite_proximity(
            {'type': 'church', 'language': ' ', 'cultural_tags': [' ']},
            {'type': 'hospital', 'language': '\t', 'cultural_tags': ['\t']},
        ) == 0.0

    def test_geo_proximity_alone_is_used_when_nothing_else_is_known(self):
        place1 = {'geo_proximity': 0.4}
        place2 = {'geo_proximity': 0.4}

        assert composite_proximity(place1, place2) == pytest.approx(0.4)


class TestNormalizeGeographicDistance:
    """Test geographic distance normalization."""
    
    def test_zero_distance_perfect_proximity(self):
        """Zero distance should return 1.0."""
        assert normalize_geographic_distance(0.0) == 1.0
    
    def test_max_distance_near_zero_proximity(self):
        """Maximum distance should return near-zero proximity."""
        result = normalize_geographic_distance(500.0)
        assert 0.0 < result < 0.1
    
    def test_exponential_decay(self):
        """Should follow exponential decay pattern."""
        d1 = normalize_geographic_distance(50.0)
        d2 = normalize_geographic_distance(100.0)
        d3 = normalize_geographic_distance(200.0)
        
        # Each doubling should reduce proximity
        assert d1 > d2 > d3
    
    def test_negative_distance_raises_error(self):
        """Negative distance should raise ValueError."""
        with pytest.raises(ValueError, match="Distance cannot be negative"):
            normalize_geographic_distance(-10.0)
    
    def test_custom_max_distance(self):
        """Should accept custom maximum distance."""
        result = normalize_geographic_distance(100.0, max_distance_km=100.0)
        assert 0.0 < result < 0.2


class TestEdgeCases:
    """Edge case tests for proximity calculator."""
    
    def test_identical_locations_all_dimensions(self):
        """Identical locations should return maximum proximity."""
        # PC-EC-001 from TEST_PLAN
        place = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian', 'traditional'],
            'geo_proximity': 1.0
        }
        
        result = composite_proximity(place, place)
        assert result == pytest.approx(1.0, abs=0.01)
    
    def test_completely_different_locations(self):
        """Completely different locations should return low proximity."""
        place1 = {
            'type': 'church',
            'language': 'english',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.0
        }
        place2 = {
            'type': 'restaurant',
            'language': 'chinese',
            'cultural_tags': ['asian', 'food'],
            'geo_proximity': 0.0
        }
        
        result = composite_proximity(place1, place2)
        assert result == pytest.approx(0.0, abs=0.01)
    
    def test_unicode_in_tags(self):
        """Should handle Unicode characters in tags."""
        tags1 = ['café', 'français']
        tags2 = ['café', 'français']
        assert cultural_similarity(tags1, tags2) == 1.0
    
    def test_very_long_tag_lists(self):
        """Should handle large tag lists efficiently."""
        tags1 = [f'tag_{i}' for i in range(100)]
        tags2 = [f'tag_{i}' for i in range(50, 150)]
        
        # 50 common out of 150 total = 0.333...
        result = cultural_similarity(tags1, tags2)
        assert result == pytest.approx(0.333, abs=0.01)


class TestClusterPlacesDBSCAN:
    """Test DBSCAN clustering over composite proximity distance matrix."""

    def test_empty_places_returns_empty_list(self):
        assert cluster_places_dbscan([]) == []

    def test_clusters_similar_places_and_marks_outlier_as_noise(self):
        places = [
            {
                'type': 'church',
                'language': 'english',
                'cultural_tags': ['christian', 'community'],
                'geo_proximity': 0.95,
            },
            {
                'type': 'church',
                'language': 'english',
                'cultural_tags': ['christian', 'traditional'],
                'geo_proximity': 0.90,
            },
            {
                'type': 'hospital',
                'language': 'spanish',
                'cultural_tags': ['medical', 'clinical'],
                'geo_proximity': 0.05,
            },
        ]
        labels = cluster_places_dbscan(places, eps=0.35, min_samples=2)
        assert len(labels) == 3
        assert labels[0] == labels[1]
        assert labels[0] >= 0
        assert labels[2] == -1

    def test_invalid_parameters_raise_value_error(self):
        with pytest.raises(ValueError, match="eps must be greater than zero"):
            cluster_places_dbscan([], eps=0.0)
        with pytest.raises(ValueError, match="min_samples must be at least 1"):
            cluster_places_dbscan([], eps=0.4, min_samples=0)


class TestGradedCategoricalProximity:
    """Opt-in graded place-type proximity (place-family taxonomy)."""

    def test_same_type_is_perfect_match(self):
        assert graded_categorical_proximity('church', 'church') == 1.0
        assert graded_categorical_proximity('Restaurant', ' restaurant ') == 1.0

    def test_related_faith_places_are_graded(self):
        assert graded_categorical_proximity('church', 'mosque') == pytest.approx(0.75)
        assert graded_categorical_proximity('church', 'temple') == pytest.approx(0.75)
        assert graded_categorical_proximity('mosque', 'synagogue') == pytest.approx(0.75)
        assert graded_categorical_proximity('church', 'cathedral') == pytest.approx(0.75)

    def test_same_family_different_subfamily(self):
        assert graded_categorical_proximity('park', 'beach') == pytest.approx(0.5)
        assert graded_categorical_proximity('park', 'forest') == pytest.approx(0.5)
        assert graded_categorical_proximity('cafe', 'restaurant') == pytest.approx(0.5)
        assert graded_categorical_proximity('hospital', 'pharmacy') == pytest.approx(0.5)

    def test_same_subfamily_is_closer_than_same_family(self):
        assert graded_categorical_proximity('park', 'garden') == pytest.approx(0.75)
        assert graded_categorical_proximity('beach', 'lake') == pytest.approx(0.75)
        assert graded_categorical_proximity('cafe', 'coffee_shop') == pytest.approx(0.75)
        assert graded_categorical_proximity('clinic', 'hospital') == pytest.approx(0.75)

    def test_unrelated_types_score_zero(self):
        assert graded_categorical_proximity('church', 'park') == 0.0
        assert graded_categorical_proximity('church', 'restaurant') == 0.0
        assert graded_categorical_proximity('hospital', 'park') == 0.0
        assert graded_categorical_proximity('school', 'museum') == 0.0

    def test_dreams_scene_categories_match_their_family(self):
        assert graded_categorical_proximity('faith_community', 'church') == pytest.approx(0.5)
        assert graded_categorical_proximity('faith_community', 'mosque') == pytest.approx(0.5)
        assert graded_categorical_proximity(
            'clinical_or_institutional', 'hospital'
        ) == pytest.approx(0.5)
        assert graded_categorical_proximity(
            'outdoor_or_wilderness', 'beach'
        ) == pytest.approx(0.5)
        assert graded_categorical_proximity(
            'residential_or_transitional', 'shelter_or_dropin'
        ) == pytest.approx(0.5)
        assert graded_categorical_proximity('faith_community', 'park') == 0.0

    def test_benchmark_place_types_are_in_the_taxonomy(self):
        assert graded_categorical_proximity('museum', 'theater') == pytest.approx(0.75)
        assert graded_categorical_proximity('school', 'university') == pytest.approx(0.75)
        assert graded_categorical_proximity('library', 'school') == pytest.approx(0.5)
        assert graded_categorical_proximity('gym', 'hospital') == pytest.approx(0.5)
        assert graded_categorical_proximity('bank', 'atm') == pytest.approx(0.75)
        assert graded_categorical_proximity('pharmacy', 'hospital') == pytest.approx(0.5)

    def test_normalization_and_aliases(self):
        assert graded_categorical_proximity('Coffee Shop', 'cafe') == pytest.approx(0.75)
        assert graded_categorical_proximity('place-of-worship', 'church') == pytest.approx(0.75)
        assert graded_categorical_proximity('gymnasium', 'gym') == pytest.approx(0.75)

    def test_unknown_types_only_match_themselves(self):
        assert graded_categorical_proximity('spaceport', 'spaceport') == 1.0
        assert graded_categorical_proximity('spaceport', 'church') == 0.0
        assert graded_categorical_proximity('spaceport', 'starport') == 0.0

    def test_empty_inputs_score_zero(self):
        assert graded_categorical_proximity('', 'church') == 0.0
        assert graded_categorical_proximity('church', '') == 0.0
        assert graded_categorical_proximity('', '') == 0.0
        assert graded_categorical_proximity(' ', ' ') == 0.0
        assert graded_categorical_proximity('\t', '\t') == 0.0
        assert categorical_proximity(' ', ' ', graded=True) == 0.0

    def test_symmetry(self):
        pairs = [
            ('church', 'mosque'),
            ('park', 'beach'),
            ('park', 'garden'),
            ('cafe', 'restaurant'),
            ('hospital', 'pharmacy'),
            ('faith_community', 'church'),
            ('church', 'park'),
            ('spaceport', 'church'),
        ]
        for a, b in pairs:
            assert graded_categorical_proximity(a, b) == pytest.approx(
                graded_categorical_proximity(b, a)
            )

    def test_opt_in_flag_leaves_default_behavior_unchanged(self):
        assert categorical_proximity('church', 'mosque') == 0.0
        assert categorical_proximity('church', 'mosque', graded=True) == pytest.approx(0.75)
        assert categorical_proximity('park', 'beach') == 0.0
        assert categorical_proximity('park', 'beach', graded=True) == pytest.approx(0.5)
        assert categorical_proximity('church', 'temple') == 0.5
        assert categorical_proximity('church', 'temple', graded=True) == pytest.approx(0.75)


class TestGradedLinguisticSimilarity:
    """Opt-in graded language-family similarity."""

    def test_same_language_is_perfect_match(self):
        assert graded_linguistic_similarity('portuguese', 'portuguese') == 1.0
        assert graded_linguistic_similarity('English', ' english ') == 1.0
        assert graded_linguistic_similarity('es', 'spanish') == 1.0

    def test_same_branch_is_close(self):
        assert graded_linguistic_similarity('spanish', 'portuguese') == pytest.approx(0.7)
        assert graded_linguistic_similarity('spanish', 'french') == pytest.approx(0.7)
        assert graded_linguistic_similarity('english', 'german') == pytest.approx(0.7)
        assert graded_linguistic_similarity('russian', 'polish') == pytest.approx(0.7)
        assert graded_linguistic_similarity('hindi', 'bengali') == pytest.approx(0.7)
        assert graded_linguistic_similarity('tamil', 'malayalam') == pytest.approx(0.7)

    def test_same_family_different_branch_is_lower(self):
        assert graded_linguistic_similarity('english', 'spanish') == pytest.approx(0.3)
        assert graded_linguistic_similarity('portuguese', 'russian') == pytest.approx(0.3)
        assert graded_linguistic_similarity('hindi', 'spanish') == pytest.approx(0.3)
        assert graded_linguistic_similarity('tamil', 'telugu') == pytest.approx(0.3)
        assert graded_linguistic_similarity('yupik', 'inupiaq') == pytest.approx(0.3)

    def test_unrelated_families_score_zero(self):
        assert graded_linguistic_similarity('english', 'mandarin') == 0.0
        assert graded_linguistic_similarity('spanish', 'arabic') == 0.0
        assert graded_linguistic_similarity('english', 'tamil') == 0.0

    def test_codes_and_aliases(self):
        assert graded_linguistic_similarity('es', 'pt') == pytest.approx(0.7)
        assert graded_linguistic_similarity('en', 'de') == pytest.approx(0.7)
        assert graded_linguistic_similarity('zh', 'yue') == pytest.approx(0.7)
        assert graded_linguistic_similarity('chinese', 'cantonese') == pytest.approx(0.7)
        assert graded_linguistic_similarity("Yup'ik", 'esu') == 1.0
        assert graded_linguistic_similarity('iñupiaq', 'inupiaq') == 1.0

    def test_unknown_languages_only_match_themselves(self):
        assert graded_linguistic_similarity('klingon', 'klingon') == 1.0
        assert graded_linguistic_similarity('klingon', 'spanish') == 0.0
        assert graded_linguistic_similarity('klingon', 'elvish') == 0.0

    def test_empty_inputs_score_zero(self):
        assert graded_linguistic_similarity('', 'english') == 0.0
        assert graded_linguistic_similarity('english', '') == 0.0
        assert graded_linguistic_similarity('', '') == 0.0
        assert graded_linguistic_similarity(' ', ' ') == 0.0
        assert graded_linguistic_similarity('\t', '\t') == 0.0
        assert linguistic_similarity(' ', ' ', graded=True) == 0.0

    def test_symmetry(self):
        pairs = [
            ('spanish', 'portuguese'),
            ('english', 'spanish'),
            ('english', 'mandarin'),
            ('es', 'pt'),
            ('tamil', 'telugu'),
            ('klingon', 'spanish'),
        ]
        for a, b in pairs:
            assert graded_linguistic_similarity(a, b) == pytest.approx(
                graded_linguistic_similarity(b, a)
            )

    def test_opt_in_flag_leaves_default_behavior_unchanged(self):
        assert linguistic_similarity('spanish', 'portuguese') == 0.0
        assert linguistic_similarity(
            'spanish', 'portuguese', graded=True
        ) == pytest.approx(0.7)
        assert linguistic_similarity('english', 'spanish') == 0.0
        assert linguistic_similarity(
            'english', 'spanish', graded=True
        ) == pytest.approx(0.3)


class TestGradedCompositeProximity:
    """composite_proximity(graded=True) integration."""

    def test_default_composite_is_unchanged(self):
        church = {'type': 'church', 'language': 'spanish'}
        mosque = {'type': 'mosque', 'language': 'portuguese'}
        assert composite_proximity(church, mosque) == 0.0

    def test_graded_categorical_only(self):
        church = {'type': 'church'}
        mosque = {'type': 'mosque'}
        assert composite_proximity(church, mosque, graded=True) == pytest.approx(0.75)
        assert composite_proximity(church, {'type': 'park'}, graded=True) == 0.0

    def test_graded_language_only(self):
        place1 = {'language': 'spanish'}
        place2 = {'language': 'portuguese'}
        assert composite_proximity(place1, place2, graded=True) == pytest.approx(0.7)

    def test_graded_weighted_sum(self):
        place1 = {
            'type': 'church',
            'language': 'spanish',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.5,
        }
        place2 = {
            'type': 'mosque',
            'language': 'portuguese',
            'cultural_tags': ['christian'],
            'geo_proximity': 0.5,
        }
        # 0.3*0.5 + 0.4*0.75 + 0.15*0.7 + 0.15*1.0 = 0.705
        assert composite_proximity(place1, place2, graded=True) == pytest.approx(0.705)

    def test_graded_renormalises_over_known_dimensions(self):
        place1 = {'type': 'church', 'language': 'spanish'}
        place2 = {'type': 'mosque', 'language': 'portuguese'}
        # (0.4*0.75 + 0.15*0.7) / (0.4 + 0.15) = 0.405 / 0.55
        assert composite_proximity(place1, place2, graded=True) == pytest.approx(
            0.405 / 0.55
        )

    def test_graded_is_symmetric(self):
        place1 = {
            'type': 'park',
            'language': 'english',
            'cultural_tags': ['outdoor'],
            'geo_proximity': 0.2,
        }
        place2 = {
            'type': 'beach',
            'language': 'german',
            'cultural_tags': ['outdoor', 'water'],
            'geo_proximity': 0.8,
        }
        assert composite_proximity(place1, place2, graded=True) == pytest.approx(
            composite_proximity(place2, place1, graded=True)
        )

    def test_graded_missing_dimensions_behave_like_default(self):
        assert composite_proximity({}, {}, graded=True) == 0.0
        assert composite_proximity(
            {'type': 'church'}, {'type': 'church'}, graded=True
        ) == pytest.approx(1.0)
        assert composite_proximity(
            {'geo_proximity': 0.4}, {'geo_proximity': 0.4}, graded=True
        ) == pytest.approx(0.4)

    def test_whitespace_only_language_is_treated_as_missing(self):
        """A park and a beach still score 0.5 when language is whitespace-only."""
        place1 = {'type': 'park', 'language': ' '}
        place2 = {'type': 'beach', 'language': ' '}
        assert composite_proximity(place1, place2, graded=True) == pytest.approx(0.5)
        assert composite_proximity(
            {'type': 'park'}, {'type': 'beach'}, graded=True
        ) == pytest.approx(0.5)


class TestGradedClusterPlacesDBSCAN:
    """cluster_places_dbscan(graded=True) uses graded similarity."""

    def test_graded_flag_changes_clustering(self):
        places = [
            {'type': 'church', 'language': 'spanish', 'geo_proximity': 0.5},
            {'type': 'mosque', 'language': 'portuguese', 'geo_proximity': 0.5},
            {'type': 'park', 'language': 'english', 'geo_proximity': 0.5},
        ]
        assert cluster_places_dbscan(places, eps=0.4, min_samples=2) == [-1, -1, -1]
        labels = cluster_places_dbscan(places, eps=0.4, min_samples=2, graded=True)
        assert labels[0] == labels[1]
        assert labels[0] >= 0
        assert labels[2] == -1
