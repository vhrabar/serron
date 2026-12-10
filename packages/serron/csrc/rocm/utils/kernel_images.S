// The ROCm kernel images, pulled into _C_rocm with .incbin, and one table of them per kernel file.

// One image of the kernel file \kernels for \target: its bytes, its target name, and its row in the table being built.
// A row is a serron::rocm::EmbeddedImage: the target name, the first byte and one past the last byte.
.macro serron_image kernels, target
    .pushsection .rodata
    .balign 16
.Lbegin\@:
    .incbin "\kernels\()_\target\().img"
.Lend\@:
    .popsection

    .pushsection .rodata.str1.1, "aMS", @progbits, 1
.Lname\@:
    .asciz "\target"
    .popsection

    .quad .Lname\@, .Lbegin\@, .Lend\@
.endm

// The table of every image of the kernel file \kernels, and its row count.
.macro serron_images kernels
    .section .data.rel.ro, "aw"
    .balign 8
    .globl serron_\kernels\()_images
    .hidden serron_\kernels\()_images
    .type serron_\kernels\()_images, @object
serron_\kernels\()_images:
    .irp target, SERRON_IMAGE_TARGETS
    serron_image \kernels, \target
    .endr
.Ltable_end\@:
    .size serron_\kernels\()_images, .Ltable_end\@ - serron_\kernels\()_images

    .section .rodata
    .balign 8
    .globl serron_\kernels\()_image_count
    .hidden serron_\kernels\()_image_count
    .type serron_\kernels\()_image_count, @object
    .size serron_\kernels\()_image_count, 8
serron_\kernels\()_image_count:
    .quad (.Ltable_end\@ - serron_\kernels\()_images) / 24
.endm

serron_images forward
serron_images backward

.section .note.GNU-stack, "", @progbits
