#pragma once

#include <string>
#include <cstdint>


namespace diskann{

float cached_pages_percentage(const std::string& path);
void drop_page_cache(const std::string& path);
void load_pages(const std::string& path, double sampling_rate);

}
