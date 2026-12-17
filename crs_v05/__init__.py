"""Empirical tabular synthesis."""

from .synth import solve, Model
from .bank import Bank

__version__ = "0.5"  # legacy solver API version
from .calibration import calibrate
from .precondition import solve_preconditioned, solve_residual

from .continual import RelationSpace
from .lawspace import LawSpace

from .residualspace import ResidualLawSpace

from .quotientspace import QuotientLawSpace

from .growthspace import GrowthLawSpace
from .accuracyspace import AccuracyLawSpace

from .abstractspace import AbstractRelationSpace

from .invariantspace import propose_conditional, ConditionalResult, audit_gain

from .relationgeometry import propose_geometry, GeometryResult, placed_functional, fuse_tangent_bounds

from .splitspace import propose_split, SplitLawSpace

from .metricspace import propose_metric, MetricResult

from .positiongeometry import propose_position, PositionModel

from .placedkernel import propose_placed, PlacedModel

from .conditionedkernel import propose_conditioned, ConditionedModel

from .observationquotient import compile_observations, learned_relation_geometry, ObservationPath

from .relationir import propose_geometry_family,predict_geometry_family
from .adaptivegeometry import propose_adaptive_geometry, AdaptiveGeometryResult
from .spectraltransfer import propose_spectral_transfer, resolvent_family
from .multirelation import learn_historical_relations, propose_multi_relation, HistoricalRelations
from .referencegeometry import propose_reference_geometry, compile_biharmonic, learn_reference_residual, ReferenceGeometryModel
from .directiontransfer import source_basis, directional_weights, propose_directional_transfer, DirectionalModel
from .directiontransfer import propose_directional_geometry, DirectionalGeometryModel
from .invarianttransfer import consensus_basis, MeanHistory, TransferAudit, audit_transfer, apply_audit
from .invarianttransfer import audit_policy, AuditedTransferPolicy
from .crossfitcertificate import fit_crossfit_policy, CrossfitCertificate, paired_gain_lcb, betting_audit, directional_family
from .affinecompile import AffineAccumulator, CompiledAffine, compile_affine_history
from .weightedaffine import WeightedAffineBank, GroupCorrection, fit_group_corrections
from .weightedaffine import audit_group_corrections
from .basiscompile import BasisBank, CompiledBasis
from .basisguard import GuardedBasisTransfer, fit_guarded_basis_transfer

from .basisdependency import DependencyBasis, learn_dependency_basis
from .basisexecution import BasisExecution, DependencyExecution, compile_basis_execution, compile_dependency_execution

from .relationatlas import RelationAtlas, AtlasPredictor, build_relation_atlas, learn_relation_atlas, fit_relation_atlas
from .knowledgeposterior import SourceInformation, compile_source_information, fit_information_family
from .patchrelations import PatchRelations, PatchBasis, learn_patch_relations, learn_patch_basis, patch_weights
from .predictiveledger import GainLedger, GainPredictor, learn_gain_ledger, fit_gain_predictors, compile_reference, audit_gain_predictors
