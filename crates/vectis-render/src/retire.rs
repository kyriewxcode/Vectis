//! Physical allocations keep their own last-use vector. A reload creates a new
//! generation, never an alias of an object still queued for destruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fences {
    pub direct: u64,
    pub compute: u64,
    pub copy: u64,
}
impl Fences {
    pub fn direct(direct: u64) -> Self {
        Self {
            direct,
            ..Self::default()
        }
    }
    pub fn reached(self, complete: Self) -> bool {
        self.direct <= complete.direct
            && self.compute <= complete.compute
            && self.copy <= complete.copy
    }
    pub fn mark(&mut self, other: Self) {
        self.direct = self.direct.max(other.direct);
        self.compute = self.compute.max(other.compute);
        self.copy = self.copy.max(other.copy);
    }
}
pub struct Retirement<T> {
    pending: Vec<(Fences, u64, T)>,
    bytes: u64,
}
impl<T> Default for Retirement<T> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            bytes: 0,
        }
    }
}
impl<T> Retirement<T> {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn enqueue(&mut self, fences: Fences, bytes: u64, item: T) {
        self.pending.push((fences, bytes, item));
        self.bytes += bytes;
    }
    pub fn collect(&mut self, completed: Fences) -> Vec<T> {
        let mut free = Vec::new();
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].0.reached(completed) {
                let (_, bytes, item) = self.pending.swap_remove(i);
                self.bytes -= bytes;
                free.push(item);
            } else {
                i += 1
            }
        }
        free
    }
}
#[test]
fn m3_retire_queues() {
    let mut q = Retirement::default();
    let mut last = Fences {
        direct: 2,
        copy: 12,
        compute: 3,
    };
    last.mark(Fences::direct(7));
    q.enqueue(last, 100, "geom");
    q.enqueue(Fences::direct(6), 20, "slot");
    assert_eq!(q.collect(Fences::direct(8)), ["slot"]);
    assert_eq!(q.bytes(), 100);
    assert!(q
        .collect(Fences {
            copy: 13,
            compute: 2,
            direct: 10
        })
        .is_empty());
    assert!(q.collect(Fences { direct: 6, ..last }).is_empty());
    assert_eq!(q.collect(last), ["geom"]);
    assert_eq!(q.bytes(), 0);
}
