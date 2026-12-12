"""Course Advisor: an explainable AI study-planning assistant (COMP3071 A3)."""
from .catalogue import Catalogue
from .nlp import IntentClassifier, EntityExtractor
from .planner import GraduationPlan, Planner, WhatIfResult
from .rules import RuleEngine
from .recommender import Recommender
from .router import CourseAdvisor, Profile

__all__ = ["Catalogue", "IntentClassifier", "EntityExtractor", "RuleEngine",
           "Recommender", "CourseAdvisor", "Profile",
           "Planner", "GraduationPlan", "WhatIfResult"]
