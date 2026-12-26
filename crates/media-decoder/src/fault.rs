pub fn now() {
    unsafe { core::ptr::read_volatile(core::ptr::null::<u8>()) };
}
