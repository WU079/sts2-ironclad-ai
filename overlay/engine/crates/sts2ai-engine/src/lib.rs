//! Slay the Spire 2's combat, for the SL planner's search. See engine/DESIGN.md.
//!
//! `gen` is the game's own code, translated by `port` (not in git; built by engine/gen.sh). `rt` is what the translated
//! code stands on. `manual` is the part of the game's core that is written by hand, one module per C# class.

// The game's arithmetic wraps on overflow, as C# does by default; the profiles in Cargo.toml turn the checks off.
#![allow(clippy::too_many_arguments)]

#[path = "gen/mod.rs"]
pub mod r#gen;
pub mod determinize;
pub mod drawlog;
pub mod ffi;
pub mod import;
pub mod keys;
pub mod legal;
pub mod manual;
pub mod observe;
pub mod prompt;
pub mod protocol;
pub mod rt;
pub mod search;
pub mod world;

/// The allocator of everything the engine allocates (Cargo.toml says why).
#[cfg(not(any(feature = "count-alloc", feature = "track-alloc")))]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// A diagnostic allocator (feature `track-alloc`): the system's, counting the bytes the engine holds, so a search's
/// growth can be told from its freed pages' staying committed (search/ffi.rs prints it per search).
#[cfg(feature = "track-alloc")]
pub mod track {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicIsize, Ordering};

    pub static LIVE: AtomicIsize = AtomicIsize::new(0);
    pub static PEAK: AtomicIsize = AtomicIsize::new(0);

    pub struct Track;

    fn add(bytes: isize) -> isize {
        let now = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let peak = PEAK.load(Ordering::Relaxed);
        if now > peak {
            PEAK.store(now, Ordering::Relaxed);
        }
        now
    }

    unsafe impl GlobalAlloc for Track {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let p = unsafe { System.alloc(layout) };
            if !p.is_null() {
                add(layout.size() as isize);
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
            add(-(layout.size() as isize));
            unsafe { System.dealloc(p, layout) }
        }
        unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let q = unsafe { System.realloc(p, layout, new_size) };
            if !q.is_null() {
                add(new_size as isize - layout.size() as isize);
            }
            q
        }
    }
}

#[cfg(feature = "track-alloc")]
#[global_allocator]
static ALLOCATOR: track::Track = track::Track;
