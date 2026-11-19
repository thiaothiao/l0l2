set(CMAKE_INCLUDE_CURRENT_DIR ON)

add_executable(production main.cpp)
target_link_libraries(production PRIVATE l0l2::headers)

add_custom_command(TARGET production POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE_DIR:production>/$<TARGET_FILE_NAME:production>
            ${CMAKE_CURRENT_BINARY_DIR}/$<TARGET_FILE_NAME:production>
)

set_target_properties(production PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
if(MSVC)
    target_compile_options(production PRIVATE /bigobj)
endif()
