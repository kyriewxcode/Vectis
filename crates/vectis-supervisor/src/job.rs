//! Keep every compiler launched by the worker in the same per-request job.
//! The parent owns the only job handle. A one-byte gate prevents the worker
//! from spawning anything until the operating system has attached it.
use std::io::Write;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::process::Child;
use vectis_protocol::{ErrorCode, ProtocolError};
use windows::Win32::{Foundation::HANDLE, System::JobObjects::*};

pub fn attach(child: &mut Child) -> Result<OwnedHandle, ProtocolError> {
    fn failed(e: windows::core::Error) -> ProtocolError {
        ProtocolError::new(
            ErrorCode::WorkerSpawnFailed,
            format!("create isolated worker job: {e}"),
        )
    }
    let job = unsafe {
        let raw = CreateJobObjectW(None, None).map_err(failed)?;
        // CreateJobObjectW returned an owned, non-inheritable kernel handle.
        let job = OwnedHandle::from_raw_handle(raw.0);
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            raw,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&limits).cast(),
            std::mem::size_of_val(&limits) as u32,
        )
        .map_err(failed)?;
        AssignProcessToJobObject(raw, HANDLE(child.as_raw_handle())).map_err(failed)?;
        job
    };
    let mut pipe = child
        .stdin
        .take()
        .ok_or_else(|| ProtocolError::new(ErrorCode::WorkerSpawnFailed, "worker gate missing"))?;
    pipe.write_all(&[1])
        .map_err(|e| ProtocolError::new(ErrorCode::WorkerExited, format!("worker startup: {e}")))?;
    Ok(job)
}
