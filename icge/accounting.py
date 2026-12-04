"""Physical-channel accounting from the formal comparison protocol."""
from copy import deepcopy

ROLES = ("D1", "D2", "S1", "S2", "I", "C")

def channels(graph):
    return {(ROLES[i], ROLES[j]) for i in range(6) for j in range(6) if graph[i][j]}


class ChannelLedger:
    """A directed agent-pair is one physical channel, regardless of message type.

    Pay its daily activation fee once (all rounds/messages included). At each
    deployed topology transition pay actual additions/removals. The final
    aggregator is a separate node; its six incoming channels are not free.
    Spatial/temporal messages on the same agent-pair share a physical channel.
    """
    def __init__(self, case):
        self.case, self.active = case, set()
        self.begin_day()

    def begin_day(self):
        self.used, self.transitions = set(), []
        self.adds = self.deletes = 0

    def deploy(self, edges, stage):
        edges = set(map(tuple, edges))
        for a, b in edges:
            if a not in ROLES or b not in [*ROLES, 'FINAL_C'] or a == b:
                raise ValueError('Invalid physical channel')
            if b in ROLES and not self.case.allowed[ROLES.index(a)][ROLES.index(b)]:
                raise ValueError('Forbidden worker channel')
        added, deleted = edges-self.active, self.active-edges
        self.adds += len(added)
        self.deletes += len(deleted)
        self.used |= edges
        self.active = edges
        self.transitions.append(dict(stage=stage, active=sorted(edges), added=sorted(added), deleted=sorted(deleted)))

    def fee(self, edge):
        a, b = edge
        return self.case.cost[0][1] if b == 'FINAL_C' else self.case.cost[ROLES.index(a)][ROLES.index(b)]

    def report(self):
        return dict(communication=sum(self.fee(e) for e in sorted(self.used)),
                    editing=self.adds*self.case.add+self.deletes*self.case.delete,
                    graph_changes=self.adds+self.deletes, graph_edges=len(self.used),
                    adds=self.adds, deletes=self.deletes, daily_channels=sorted(self.used),
                    transitions=deepcopy(self.transitions))
