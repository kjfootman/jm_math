use env_logger::{Builder, fmt::Formatter};
use jm_lib::error::Error;
use log::Record;
use std::io::Write;

fn formatter(buf: &mut Formatter, record: &Record<'_>) -> std::io::Result<()> {
    let now = jiff::ZonedDateTime::now();
    let style = buf.default_level_style(record.level());
    // let file = record.file().unwrap_or("unkown");
    let line = record.line().unwrap_or(0);

    writeln!(
        buf,
        "[{} {style}{}{style:#} {}:{}] {}",
        now.strftime("%Y-%m-%d %H:%M:%S"),
        record.level(),
        record.target(),
        line,
        record.args(),
    )
}

pub fn init_env_logger() -> Result<(), Error> {
    Builder::from_default_env().format(formatter).try_init()?;

    Ok(())
}
