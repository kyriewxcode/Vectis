//! Small single-queue graph. Single initial writer, optional ordered UAV update,
//! readers of the resulting version and optional final state. Names also label PIX events.
use anyhow::{bail, ensure, Result};
use std::collections::{BTreeMap, BTreeSet};
pub type Name = &'static str;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum State {
    Common,
    Uav,
    Indirect,
    Target,
    Depth,
    DepthRead,
    Source,
    Destination,
    Shader,
    /// DXR acceleration structures never leave their allocation state.
    /// The build pass orders its BLAS and TLAS writes with UAV barriers.
    Acceleration,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Access {
    Read(Name, State),
    Write(Name, State),
    Update(Name),
}
use Access::*;

impl Access {
    fn parts(self) -> (Name, State) {
        match self {
            Read(n, s) | Write(n, s) => (n, s),
            Update(n) => (n, State::Uav),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Barrier {
    Transition(Name, State, State),
    OrderUav(Name),
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub passes: Vec<(Name, Vec<Barrier>)>,
    pub finish: Vec<Barrier>,
    pub lifetime: BTreeMap<Name, (usize, usize)>,
}
#[derive(Default)]
pub struct Graph {
    imported: BTreeMap<Name, State>,
    exported: BTreeMap<Name, State>,
    passes: Vec<(Name, Vec<Access>)>,
}
impl Graph {
    pub fn import(&mut self, name: Name, state: State) {
        self.imported.insert(name, state);
    }
    pub fn export(&mut self, name: Name, state: State) {
        self.exported.insert(name, state);
    }
    pub fn pass(&mut self, name: Name, access: impl IntoIterator<Item = Access>) {
        self.passes.push((name, access.into_iter().collect()))
    }
    pub fn compile(&self) -> Result<Plan> {
        let mut writers = BTreeMap::new();
        let mut updates = BTreeMap::new();
        let mut names = BTreeSet::new();
        for (i, (pass, uses)) in self.passes.iter().enumerate() {
            ensure!(names.insert(pass), "duplicate pass {pass}");
            let mut seen = BTreeSet::new();
            for &a in uses {
                let (n, s) = a.parts();
                ensure!(seen.insert(n), "{pass}: conflicting accesses to {n}");
                match a {
                    Write(..) => {
                        ensure!(
                            matches!(
                                s,
                                State::Target
                                    | State::Uav
                                    | State::Depth
                                    | State::Destination
                                    | State::Acceleration
                            ),
                            "{pass}: invalid write {n}"
                        );
                        ensure!(
                            writers.insert(n, i).is_none(),
                            "{pass}: multiple writers of {n}"
                        );
                    }
                    Update(_) => ensure!(
                        updates.insert(n, i).is_none(),
                        "{pass}: concurrent UAV updates to {n}"
                    ),
                    Read(..) => ensure!(
                        matches!(
                            s,
                            State::Indirect
                                | State::Shader
                                | State::Source
                                | State::Uav
                                | State::DepthRead
                                | State::Acceleration
                        ),
                        "{pass}: invalid read {n}"
                    ),
                }
            }
        }
        let mut prereq = vec![BTreeSet::new(); self.passes.len()];
        for (i, (pass, uses)) in self.passes.iter().enumerate() {
            for &a in uses {
                let n = a.parts().0;
                let producer = match a {
                    Write(..) => continue,
                    Update(_) => writers.get(n),
                    Read(..) => updates.get(n).or_else(|| writers.get(n)),
                };
                if let Some(&p) = producer {
                    prereq[i].insert(p);
                } else {
                    ensure!(
                        self.imported.contains_key(n),
                        "{pass}: uninitialized read of {n}"
                    );
                }
            }
        }
        let mut done = BTreeSet::new();
        let mut plan = Plan::default();
        let mut states = self.imported.clone();
        while done.len() < self.passes.len() {
            let Some(i) =
                (0..self.passes.len()).find(|i| !done.contains(i) && prereq[*i].is_subset(&done))
            else {
                bail!("render pass dependency cycle in {:?}", names)
            };
            let t = done.len();
            done.insert(i);
            let (name, uses) = &self.passes[i];
            let mut barriers = Vec::new();
            for &a in uses {
                let (n, s) = a.parts();
                let old = states.insert(n, s).unwrap_or(State::Common);
                plan.lifetime.entry(n).or_insert((t, t)).1 = t;
                if old != s {
                    ensure!(
                        old != State::Acceleration && s != State::Acceleration,
                        "{name}: illegal acceleration structure transition for {n}"
                    );
                    barriers.push(Barrier::Transition(n, old, s))
                } else if s == State::Uav {
                    barriers.push(Barrier::OrderUav(n))
                }
            }
            plan.passes.push((*name, barriers));
        }
        for (&n, &s) in &self.exported {
            let Some(&old) = states.get(n) else {
                bail!("uninitialized export {n}")
            };
            plan.lifetime.entry(n).or_insert((0, 0)).1 = done.len();
            if old != s {
                ensure!(
                    old != State::Acceleration && s != State::Acceleration,
                    "illegal acceleration structure export for {n}"
                );
                plan.finish.push(Barrier::Transition(n, old, s));
            }
        }
        Ok(plan)
    }
}

#[test]
fn m9_acceleration_order() {
    use State::*;
    let mut g = Graph::default();
    g.import("tlas", Acceleration);
    g.pass("opaque", [Read("tlas", Acceleration)]);
    g.pass("dxr_build", [Write("tlas", Acceleration)]);
    let plan = g.compile().unwrap();
    assert_eq!(plan.passes, [("dxr_build", vec![]), ("opaque", vec![])]);
    assert_eq!(plan.lifetime["tlas"], (0, 1));
    g.export("tlas", Common);
    assert!(g.compile().is_err());
}

#[test]
fn m3_graph_dependencies() {
    use State::*;
    let mut g = Graph::default();
    g.pass("read", [Read("rgb", Source)]);
    assert!(g.compile().unwrap_err().to_string().contains("rgb"));
    g.pass("shade", [Write("rgb", Target), Read("commands", Indirect)]);
    g.pass("cull", [Write("commands", Uav)]);
    let p = g.compile().unwrap();
    assert_eq!(p, g.compile().unwrap());
    assert_eq!(
        p.passes.iter().map(|p| p.0).collect::<Vec<_>>(),
        ["cull", "shade", "read"]
    );
    assert_eq!(p.lifetime["commands"], (0, 1));
    g.pass("second", [Write("rgb", Target)]);
    assert!(g.compile().is_err());
    let mut g = Graph::default();
    g.pass("A", [Read("b", Shader), Write("a", Uav)]);
    g.pass("B", [Read("a", Shader), Write("b", Uav)]);
    assert!(g.compile().unwrap_err().to_string().contains("cycle"));
}

#[test]
fn m3_graph_barriers() {
    use Barrier::*;
    use State::*;
    let mut g = Graph::default();
    g.import("arg", Source);
    g.pass("draw", [Read("arg", Indirect)]);
    g.pass("cull", [Update("arg")]);
    g.pass("reset", [Write("arg", Uav)]);
    g.export("arg", Source);
    let p = g.compile().unwrap();
    assert_eq!(p.passes[0].1, [Transition("arg", Source, Uav)]);
    assert_eq!(p.passes[1].1, [OrderUav("arg")]);
    assert_eq!(p.passes[2].1, [Transition("arg", Uav, Indirect)]);
    assert_eq!(p.finish, [Transition("arg", Indirect, Source)]);
    assert_eq!(p.lifetime["arg"], (0, 3));
}
