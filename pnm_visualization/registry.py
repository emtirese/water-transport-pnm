"""Metadata and allowed scientific operations for visualization fields."""
from dataclasses import dataclass

@dataclass(frozen=True)
class FieldSpec:
    id: str
    original_name: str
    display_name: str
    definition: str
    unit: str
    association: str
    value_kind: str
    physical_kind: str
    stages: tuple
    source: str
    methods: tuple = ('network',)
    colormap: str = 'coolwarm'
    aggregations: tuple = ()
    availability: str = 'stage-dependent'
    verification: str = 'unverified'

    def __post_init__(self):
        if not self.id or not self.unit or self.association not in ('pore', 'throat', 'cluster', 'domain', 'event'):
            raise ValueError('Field id, unit and valid association are required')
        if self.value_kind not in ('continuous', 'categorical', 'boolean', 'vector'):
            raise ValueError('Invalid value kind')
        if self.physical_kind not in ('intensive', 'extensive', 'signed_rate', 'geometric', 'identifier', 'categorical'):
            raise ValueError('Invalid physical kind')
        for name in ('stages', 'methods', 'aggregations'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        forbidden = {'mean', 'weighted_mean', 'sum'} if self.value_kind in ('categorical', 'boolean') else set()
        if forbidden.intersection(self.aggregations):
            raise ValueError('Categorical and boolean fields cannot be numerically aggregated')
        if self.physical_kind == 'intensive' and 'sum' in self.aggregations:
            raise ValueError('Intensive quantities cannot be summed')
        if self.physical_kind == 'identifier' and {'mean', 'weighted_mean', 'sum'}.intersection(self.aggregations):
            raise ValueError('Identifiers cannot be numerically aggregated')
        if self.physical_kind == 'extensive' and {'mean', 'weighted_mean'}.intersection(self.aggregations):
            raise ValueError('Extensive quantities require an explicit physical denominator')

class FieldRegistry:
    def __init__(self):
        self._specs = {}

    def register(self, spec):
        if not isinstance(spec, FieldSpec):
            raise TypeError('Expected FieldSpec')
        if spec.id in self._specs:
            raise ValueError('Duplicate field: ' + spec.id)
        self._specs[spec.id] = spec
        return spec

    def get(self, field_id):
        return self._specs[field_id]

    def validate_operation(self, field_id, operation):
        if operation not in self.get(field_id).aggregations:
            raise ValueError(f'{operation!r} is not valid for {field_id!r}')
        return True


def default_registry():
    registry = FieldRegistry()
    for id_, original, label, unit, cmap, stages in (
        ('temperature', 'temperature_k', 'Temperature', 'K', 'coolwarm', ('final',)),
        ('h2o_mole_fraction', 'h2o_vapor_mole_fraction', 'Water-vapor mole fraction', '1', 'coolwarm', ('final',)),
        ('h2o_concentration', 'h2o_vapor_concentration_mol_per_m3', 'Water-vapor concentration', 'mol/m3', 'coolwarm', ('final',)),
        ('relative_humidity', 'post_eq17_relative_humidity', 'Relative humidity', '1', 'rh', ('final','dry_predictor')),
    ):
        registry.register(FieldSpec(id_, original, label, label, unit, 'pore', 'continuous', 'intensive', stages,
                                    'diagnostic_fields.npz', ('network','maps','profiles'), cmap,
                                    ('weighted_mean',), 'saved', 'reference artifact checked'))
    return registry
