//! Persistent, market-affine workers. Each market owns the probability and
//! markup state between the two passes. Only compact results are sent back.
use crate::market::{Market, State};
use std::ops::Range;
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};

pub struct Local {
    pub id: usize,
    pub range: Range<usize>,
    pub market: Arc<Market>,
    pub state: Option<State>,
}

type Job = Box<dyn FnOnce(&mut [Local]) + Send>;

pub struct Pool {
    senders: Vec<mpsc::Sender<Job>>,
    handles: Vec<JoinHandle<()>>,
    markets: usize,
}

// Match PyBLP's largest-first placement, followed by pair exchanges.
// Agent counts are fixed at 1,000 per year in the tutorial.
fn partition(markets: &[Arc<Market>], count: usize) -> Vec<Vec<usize>> {
    let weights: Vec<_> = markets.iter().map(|m| m.shares.len().pow(2)).collect();
    let mut ids: Vec<_> = (0..markets.len()).collect();
    ids.sort_by_key(|&i| std::cmp::Reverse(weights[i]));
    let mut bins = vec![vec![]; count];
    let mut load = vec![0; count];
    for i in ids {
        let w = (0..count).min_by_key(|&w| load[w]).unwrap();
        bins[w].push(i);
        load[w] += weights[i];
    }
    for _ in 0..count {
        let i = (0..count).min_by_key(|&i| std::cmp::Reverse(load[i])).unwrap();
        let mut best = (load[i], 0, i, 0);
        for (a, &u) in bins[i].iter().enumerate() {
            for j in 0..count {
                if i == j { continue; }
                for (b, &v) in bins[j].iter().enumerate() {
                    let cost = (load[i] - weights[u] + weights[v]).max(load[j] - weights[v] + weights[u]);
                    best = best.min((cost, a, j, b));
                }
            }
        }
        let (cost, a, j, b) = best;
        if cost >= load[i] { break; }
        let (u, v) = (bins[i][a], bins[j][b]);
        bins[i][a] = v;
        bins[j][b] = u;
        load[i] = load[i] - weights[u] + weights[v];
        load[j] = load[j] - weights[v] + weights[u];
    }
    bins
}

impl Pool {
    pub fn new(markets: &[Arc<Market>], count: usize) -> Self {
        let mut senders = Vec::new();
        let mut handles = Vec::new();
        let mut offset = 0;
        let ranges: Vec<_> = markets.iter().map(|m| {
            let start = offset;
            offset += m.shares.len();
            start..offset
        }).collect();
        for group in partition(markets, count) {
            let mut local: Vec<_> = group.into_iter().map(|id| Local {
                id, range: ranges[id].clone(), market: markets[id].clone(), state: None,
            }).collect();
            let (send, receive) = mpsc::channel::<Job>();
            senders.push(send);
            handles.push(thread::spawn(move || {
                while let Ok(job) = receive.recv() { job(&mut local); }
            }));
        }
        Self { senders, handles, markets: markets.len() }
    }

    pub fn map<T, F>(&self, f: F) -> Result<Vec<T>, String>
    where
        F: Fn(&mut Local) -> Result<T, String> + Send + Sync + 'static,
        T: Send + 'static,
    {
        let (send, receive) = mpsc::channel();
        let f = Arc::new(f);
        for worker in &self.senders {
            let tx = send.clone();
            let run = f.clone();
            worker.send(Box::new(move |group| {
                let rows: Vec<_> = group.iter_mut().map(|m| (m.id, run(m))).collect();
                let _ = tx.send(rows);
            })).map_err(|_| "Petrin worker stopped")?;
        }
        drop(send);
        let mut rows = Vec::with_capacity(self.markets);
        for _ in &self.senders {
            rows.extend(receive.recv().map_err(|_| "Petrin worker disconnected")?);
        }
        // Drain all workers on numerical failure. Return the first error in market order.
        rows.sort_unstable_by_key(|x| x.0);
        rows.into_iter().map(|(_, value)| value).collect()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.senders.clear();
        for worker in self.handles.drain(..) {
            let _ = worker.join();
        }
    }
}
