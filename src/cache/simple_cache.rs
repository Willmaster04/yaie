use std::collections::HashMap;
use std::hash::Hash;

pub struct Cache {
    capacity: usize,
    store: HashMap<CacheKey, CacheEntry>,
    access_counter: u128,
}

#[derive(Clone, Eq, Hash, PartialEq)]
pub struct CacheKey {
    pub(crate) prompt: String,
}

struct CacheEntry {
    response: String,
    last_accessed: u128,
}

impl Cache {
    pub fn new(size: usize) -> Self {
        assert!(size > 0, "Cache must have positive size");
        Cache {
            capacity: size,
            store: HashMap::with_capacity(size),
            access_counter: 0,
        }
    }

    pub fn get(&mut self, key: &CacheKey) -> Option<&String> {
        self.access_counter += 1;
        let entry = self.store.get_mut(key)?;
        entry.last_accessed = self.access_counter;
        Some(&entry.response)
    }

    pub fn insert(&mut self, key: CacheKey, response: String) {
        self.access_counter += 1;
        let last_accessed = self.access_counter;

        if let Some(entry) = self.store.get_mut(&key) {
            entry.response = response;
            entry.last_accessed = last_accessed;
            return;
        }

        if self.store.len() >= self.capacity {
            let least_recently_used = self
                .store
                .iter()
                .min_by_key(|(_, entry)| entry.last_accessed)
                .map(|(key, _)| key.clone())
                .expect("a full cache must contain an entry");
            self.store.remove(&least_recently_used);
        }

        self.store.insert(
            key,
            CacheEntry {
                response,
                last_accessed,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{Cache, CacheKey};

    fn key(prompt: &str) -> CacheKey {
        CacheKey {
            prompt: prompt.to_owned(),
        }
    }

    #[test]
    fn evicts_the_least_recently_used_entry() {
        let mut cache = Cache::new(2);
        cache.insert(key("first"), "one".to_owned());
        cache.insert(key("second"), "two".to_owned());

        assert_eq!(cache.get(&key("first")).map(String::as_str), Some("one"));
        cache.insert(key("third"), "three".to_owned());

        assert!(cache.get(&key("second")).is_none());
        assert_eq!(cache.get(&key("first")).map(String::as_str), Some("one"));
        assert_eq!(cache.get(&key("third")).map(String::as_str), Some("three"));
    }

    #[test]
    fn replacing_an_entry_does_not_evict_another_entry() {
        let mut cache = Cache::new(2);
        cache.insert(key("first"), "one".to_owned());
        cache.insert(key("second"), "two".to_owned());

        cache.insert(key("first"), "updated".to_owned());

        assert_eq!(
            cache.get(&key("first")).map(String::as_str),
            Some("updated")
        );
        assert_eq!(cache.get(&key("second")).map(String::as_str), Some("two"));
    }
}
