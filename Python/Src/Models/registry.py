"""Construção das arquiteturas BC, compartilhada por treino e inferência."""
from .CNN_HollowKnight import CNN_HollowKnight
from .GRU_HollowKnight import GRU_HollowKnight
from .MLP_HollowKnight import MLP_HollowKnight
from .MLP_Temporal import MLP_Temporal

# dropout igual ao do notebook do Kaggle (só afeta o treino)
BUILDERS = {
    'MLP': lambda F, A, W: MLP_HollowKnight(F, A, taxa_dropout=0.25),
    'MLP_TEMPORAL': lambda F, A, W: MLP_Temporal(F, A, W, taxa_dropout=0.4),
    'CNN': lambda F, A, W: CNN_HollowKnight(F, A, W, taxa_dropout=0.3),
    'GRU': lambda F, A, W: GRU_HollowKnight(F, A, W, taxa_dropout=0.3),
}


def build_network(arch, num_features, num_actions, window):
    if arch not in BUILDERS:
        raise ValueError(f"Tipo inválido! Escolha entre {', '.join(BUILDERS)}.")
    return BUILDERS[arch](num_features, num_actions, window)


def is_temporal(arch):
    return arch != 'MLP'
