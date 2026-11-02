MEMORY
{
  FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 1024K
  RAM (rwx)  : ORIGIN = 0x20000000, LENGTH = 128K
}

ENTRY(_start)

SECTIONS
{
  .text :
  {
    . = ALIGN(4);
    KEEP(*(.isr_vector))
    *(.text*)
    *(.rodata*)
    . = ALIGN(4);
    __etext = .;
  } > FLASH

  .data :
  {
    . = ALIGN(4);
    __data_start = .;
    __data_start__ = .;
    *(.data*)
    . = ALIGN(4);
    __data_end = .;
    __data_end__ = .;
  } > RAM AT > FLASH

  PROVIDE(__data_source = LOADADDR(.data));
  PROVIDE(__data_loadaddr = LOADADDR(.data));
  PROVIDE(__data_size = SIZEOF(.data));

  .bss :
  {
    . = ALIGN(4);
    __bss_start = .;
    __bss_start__ = .;
    *(.bss*)
    *(COMMON)
    . = ALIGN(4);
    __bss_end = .;
    __bss_end__ = .;
    __end__ = .;
    PROVIDE(end = .);
  } > RAM

  PROVIDE(__bss_size = SIZEOF(.bss));
  PROVIDE(__tls_base = 0);
  PROVIDE(__arm32_tls_tcb_offset = 0);

  /* Set stack top to end of RAM */
  __StackTop = ORIGIN(RAM) + LENGTH(RAM);
  PROVIDE(__stack = __StackTop);
  _estack = __StackTop;

  PROVIDE(__heap_start = end);
  PROVIDE(__heap_end = __StackTop - 0x2000);
}
