use std::collections::HashMap;
use std::hash::Hash;

pub struct Cache {
    cache_size: usize,
    store: HashMap<CacheKey, String>,
}

#[derive(Eq, Hash, PartialEq)]
pub struct CacheKey {
    pub(crate) prompt: String,
}

impl Cache {
    pub fn new(size: usize) -> Self {
        assert!(size > 0, "Cache must have positive size");
        Cache {
            cache_size: size,
            store: HashMap::with_capacity(size),
        }
    }

    pub fn get(&self, key: &CacheKey) -> Option<&String> {
        self.store.get(key)
    }

    pub fn insert(&mut self, key: CacheKey, response: String) {
        self.store.insert(key, response);
    }
}
