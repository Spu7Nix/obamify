//! A transform owns its event queue. Cancelling drops the receiver immediately,
//! so late messages cannot update another preset.
use super::{
    calculate::{self, ProgressMsg, util::GenerationSettings},
    preset::UnprocessedPreset,
};
use std::collections::VecDeque;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::{JsCast, closure::Closure};

#[derive(Clone, Default)]
struct Inbox(Arc<Mutex<VecDeque<ProgressMsg>>>);

impl Inbox {
    fn push(&self, msg: ProgressMsg, ctx: &egui::Context) {
        let mut events = self.0.lock().unwrap();
        let wake = events.is_empty();
        match msg {
            ProgressMsg::Progress(_) => events.retain(|e| !matches!(e, ProgressMsg::Progress(_))),
            ProgressMsg::UpdatePreview { .. } => {
                events.retain(|e| !matches!(e, ProgressMsg::UpdatePreview { .. }))
            }
            ProgressMsg::Done(_)
            | ProgressMsg::Cancelled
            | ProgressMsg::Error(_)
            | ProgressMsg::Fallback(_) => events.retain(|e| matches!(e, ProgressMsg::Fallback(_))),
            ProgressMsg::UpdateAssignments(_) => return, // drawing has its own channel
        }
        events.push_back(msg);
        drop(events);
        if wake {
            ctx.request_repaint();
        }
    }
}

pub(super) struct Job {
    inbox: Inbox,
    #[cfg(not(target_arch = "wasm32"))]
    cancel: Arc<AtomicBool>,
    #[cfg(target_arch = "wasm32")]
    worker: web_sys::Worker,
    #[cfg(target_arch = "wasm32")]
    _message: Closure<dyn FnMut(web_sys::MessageEvent)>,
    #[cfg(target_arch = "wasm32")]
    _error: Closure<dyn FnMut(wasm_bindgen::JsValue)>,
}

impl Job {
    pub fn drain(&self) -> VecDeque<ProgressMsg> {
        std::mem::take(&mut *self.inbox.0.lock().unwrap())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn start(
        ctx: &egui::Context,
        source: UnprocessedPreset,
        settings: GenerationSettings,
    ) -> Result<Self, String> {
        let inbox = Inbox::default();
        let cancel = Arc::new(AtomicBool::new(false));
        let ctx = ctx.clone();
        let sink = inbox.clone();
        let flag = cancel.clone();
        std::thread::Builder::new()
            .name("assignment".into())
            .spawn(move || {
                let mut emit = |m| sink.push(m, &ctx);
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    calculate::process(source, settings, &mut emit, flag).map_err(|e| e.to_string())
                }));
                match result {
                    Ok(Ok(())) => (),
                    Ok(Err(err)) => emit(ProgressMsg::Error(err)),
                    Err(_) => emit(ProgressMsg::Error(
                        "The matching worker stopped unexpectedly.".into(),
                    )),
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self { inbox, cancel })
    }

    #[cfg(target_arch = "wasm32")]
    pub fn start(
        ctx: &egui::Context,
        source: UnprocessedPreset,
        settings: GenerationSettings,
    ) -> Result<Self, String> {
        let req = calculate::worker::WorkerReq::Process { source, settings };
        let request = serde_wasm_bindgen::to_value(&req).map_err(|e| e.to_string())?;
        let opts = web_sys::WorkerOptions::new();
        opts.set_type(web_sys::WorkerType::Module);
        // Trunk.toml sets filehash=false. The worker imports only this project's bundle.
        let worker = web_sys::Worker::new_with_options("./worker.js", &opts)
            .map_err(|e| format!("Could not start worker: {e:?}"))?;
        let inbox = Inbox::default();
        let sink = inbox.clone();
        let wake = ctx.clone();
        let message = Closure::wrap(Box::new(move |e: web_sys::MessageEvent| {
            let msg = serde_wasm_bindgen::from_value(e.data())
                .unwrap_or_else(|e| ProgressMsg::Error(e.to_string()));
            sink.push(msg, &wake);
        }) as Box<dyn FnMut(_)>);
        let sink = inbox.clone();
        let wake = ctx.clone();
        let error = Closure::wrap(Box::new(move |_: wasm_bindgen::JsValue| {
            sink.push(
                ProgressMsg::Error("The matching worker failed.".into()),
                &wake,
            );
        }) as Box<dyn FnMut(_)>);
        worker.set_onmessage(Some(message.as_ref().unchecked_ref()));
        worker.set_onerror(Some(error.as_ref().unchecked_ref()));
        worker.set_onmessageerror(Some(error.as_ref().unchecked_ref()));
        let job = Self {
            inbox,
            worker,
            _message: message,
            _error: error,
        };
        job.worker
            .post_message(&request)
            .map_err(|e| format!("Could not send job: {e:?}"))?;
        Ok(job)
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        self.cancel.store(true, Ordering::Relaxed);
        #[cfg(target_arch = "wasm32")]
        {
            self.worker.set_onmessage(None);
            self.worker.set_onerror(None);
            self.worker.set_onmessageerror(None);
            self.worker.terminate();
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    #[test]
    fn cancelled_job_cannot_overwrite_a_new_one() {
        let ctx = egui::Context::default();
        let cancel = Arc::new(AtomicBool::new(false));
        let inbox = Inbox::default();
        drop(Job {
            inbox: inbox.clone(),
            cancel: cancel.clone(),
        });
        let replacement = Inbox::default();
        inbox.push(ProgressMsg::Error("late".into()), &ctx);
        assert!(cancel.load(Ordering::Relaxed));
        assert!(replacement.0.lock().unwrap().is_empty());
    }
    #[test]
    fn progress_is_bounded_and_fallback_survives_completion() {
        let queue = Inbox::default();
        let ctx = egui::Context::default();
        for i in 0..100 {
            queue.push(
                ProgressMsg::UpdatePreview {
                    width: 1,
                    height: 1,
                    data: vec![i; 3],
                },
                &ctx,
            );
            queue.push(ProgressMsg::Progress(i as f32 / 100.0), &ctx);
        }
        assert_eq!(queue.0.lock().unwrap().len(), 2);
        queue.push(ProgressMsg::Fallback("test".into()), &ctx);
        queue.push(ProgressMsg::Cancelled, &ctx);
        let mut events = queue.0.lock().unwrap();
        assert!(matches!(events.pop_front(), Some(ProgressMsg::Fallback(_))));
        assert!(matches!(events.pop_front(), Some(ProgressMsg::Cancelled)));
        assert!(events.is_empty());
    }
}
