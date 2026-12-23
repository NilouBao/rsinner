"""Static process layout. The controller and each worker obtain independent evidence."""
from dataclasses import asdict, dataclass
from functools import cached_property

from .runtime import identity


@dataclass(frozen=True)
class Topology:
    tp: int = 1
    dp: int = 1
    pp: int = 1
    pcp: int = 1
    dcp: int = 1
    ep: bool = False
    sp: bool = False
    kv_interleave: int = 1

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in
               (self.tp, self.dp, self.pp, self.pcp, self.dcp, self.kv_interleave)):
            raise ValueError("parallel dimensions must be positive integers")
        if type(self.ep) is not bool or type(self.sp) is not bool:
            raise ValueError("invalid parallel flags")
        if (self.pcp == 1 and self.tp % self.dcp or
                self.pcp > 1 and self.dcp not in (1, self.pcp, self.tp*self.pcp)):
            raise ValueError("invalid DCP partition")

    @classmethod
    def from_config(cls, config):
        p = config.parallel_config
        if getattr(p, "enable_elastic_ep", False) or getattr(p, "enable_eplb", False):
            raise ValueError("elastic EP and expert migration require a new placement contract")
        passes = getattr(getattr(config, "compilation_config", None), "pass_config", None)
        layout = cls(tp=p.tensor_parallel_size, dp=p.data_parallel_size, pp=p.pipeline_parallel_size,
                     pcp=p.prefill_context_parallel_size, dcp=p.decode_context_parallel_size,
                     ep=p.enable_expert_parallel, sp=bool(getattr(passes, "enable_sp", False)),
                     kv_interleave=getattr(p, "cp_kv_cache_interleave_size", 1))
        if p.world_size != layout.size // layout.dp or p.world_size_across_dp != layout.size:
            raise ValueError("unsupported world size or external rank layout")
        return layout

    @property
    def size(self):
        return self.dp * self.pp * self.pcp * self.tp

    @property
    def ranks(self):
        return frozenset(range(self.size))

    @cached_property
    def digest(self):
        return identity(self.spec())

    def spec(self):
        return {"order": "dp/pp/pcp/tp-v1", **asdict(self)}

    def bind(self, manifest):
        host = manifest["host"]
        if "topology" in host and host["topology"] != self.spec():
            raise ValueError("refusing to rebind an existing topology")
        return dict(manifest, host=dict(host, topology=self.spec()))

    def coords(self, rank):
        if type(rank) is not int or not 0 <= rank < self.size:
            raise ValueError("invalid global rank")
        n, tp = divmod(rank, self.tp)
        n, pcp = divmod(n, self.pcp)
        dp, pp = divmod(n, self.pp)
        return dp, pp, pcp, tp

    def members(self, rank):
        """Ordered members as constructed by vLLM initialize_model_parallel."""
        dp, pp, pcp, tp = self.coords(rank)
        width = self.tp * self.pcp
        stage = (dp*self.pp + pp)*width
        start = rank - tp
        dcp_offset = (tp*self.pcp + pcp) // self.dcp * self.dcp
        groups = dict(
            tp=list(range(start, start + self.tp)),
            dp=list(range(rank % (self.pp*width), self.size, self.pp*width)),
            pp=[(dp*self.pp+i)*width + pcp*self.tp + tp for i in range(self.pp)],
            pcp=[stage+i*self.tp+tp for i in range(self.pcp)],
            dcp=sorted(stage+(i % self.pcp)*self.tp+i//self.pcp
                       for i in range(dcp_offset, dcp_offset+self.dcp)))
        if self.ep:
            groups["ep"] = [(d*self.pp+pp)*width+i for d in range(self.dp) for i in range(width)]
        return groups

    def proof(self, rank, groups):
        if groups != self.members(rank):
            raise ValueError(f"communication group drift on rank {rank}: {groups}")
        return {"rank": rank, "layout": self.digest, "members": identity(groups)}

    def verify(self, rows):
        if not isinstance(rows, (list, tuple)) or not all(isinstance(r, dict) for r in rows):
            raise ConnectionError("invalid collective response")
        ranks = [r.get("rank") for r in rows]
        if (any(type(i) is not int for i in ranks) or len(ranks) != self.size
                or set(ranks) != self.ranks):
            raise ConnectionError(f"expected ranks 0..{self.size-1}, got {ranks}")
        for row in rows:
            rank = row["rank"]
            if row.get("layout") != self.digest or row.get("members") != identity(self.members(rank)):
                raise ConnectionError(f"topology mismatch on rank {rank}")

    def attest(self, config, parallel_state=None):
        """Read actual distributed membership locally, with no new collective."""
        if parallel_state is None:
            from vllm.distributed import parallel_state
        world = parallel_state.get_world_group()
        rank = world.rank
        if (self.from_config(config) != self or world.world_size != self.size
                or list(world.ranks) != list(range(self.size))):
            raise RuntimeError("worker world or configuration changed")
        groups = {}
        for axis in self.members(rank):
            group = getattr(parallel_state, f"get_{axis}_group")()
            members = list(group.ranks)
            if (group.rank != rank or group.world_size != len(members)
                    or group.rank_in_group != members.index(rank)):
                raise RuntimeError(f"inconsistent {axis} group on rank {rank}")
            groups[axis] = members
        return self.proof(rank, groups)


def engine_topology(engine):
    owner = getattr(engine, "llm_engine", engine)
    config = getattr(owner, "vllm_config", None)
    if getattr(config, "parallel_config", None) is None:
        raise ValueError("vLLM engine must expose its own parallel_config")
    return Topology.from_config(config)
