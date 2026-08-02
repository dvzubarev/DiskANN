#include "index_artifacts.h"

#include "storage_backend.h"

namespace diskann{

void log_artifacts(const diskann::index_artifacts_t &artifacts)
{
    // Log artifact routing table
    auto log_resolved = [](const std::string &logical) {
        auto rp = diskann::resolve_storage(logical);
        if (rp.path.is_local())
            diskann::cout << " -> local " << rp.path.local_path();
        else
            diskann::cout << " -> s3://" << rp.path.bucket() << "/" << rp.path.key();
    };

    diskann::cout << "Artifact routing table:" << std::endl;
    {
        auto rp = diskann::resolve_storage(artifacts.output_prefix);
        diskann::cout << "  output_prefix = " << artifacts.output_prefix;
        if (rp.path.is_local())
            diskann::cout << " -> local " << rp.path.local_path();
        else
            diskann::cout << " -> s3://" << rp.path.bucket() << "/" << rp.path.key();
        diskann::cout << std::endl;
    }
    for (size_t i = 0; i < diskann::kArtifactCount; ++i)
    {
        const auto &input = artifacts.input_prefix[i];
        if (!input.empty())
        {
            diskann::cout << "  " << diskann::artifact_name(static_cast<diskann::Artifact>(i))
                          << " path " << input;
            log_resolved(input);
            diskann::cout << std::endl;
        }
    }
    for (const auto &[name, input] : artifacts.named_input_prefix)
    {
        diskann::cout << "  " << name << " path " << input;
        log_resolved(input);
        diskann::cout << std::endl;
    }
    if (!artifacts.base_path.empty())
    {
        diskann::cout << "  base_path = " << artifacts.base_path;
        log_resolved(artifacts.base_path);
        diskann::cout << std::endl;
    }
    if (!artifacts.query_path.empty())
    {
        diskann::cout << "  query_path = " << artifacts.query_path;
        log_resolved(artifacts.query_path);
        diskann::cout << std::endl;
    }
    if (!artifacts.gt_path.empty())
    {
        diskann::cout << "  gt_path = " << artifacts.gt_path;
        log_resolved(artifacts.gt_path);
        diskann::cout << std::endl;
    }
}

}//diskann
