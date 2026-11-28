package com.server.edge.gallery.customtasks.embeddings

import android.content.Context
import android.os.Build
import android.util.Log
import dagger.hilt.android.qualifiers.ApplicationContext
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.TextFields
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.BackendType
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.Modality
import com.server.edge.gallery.customtasks.common.CustomTask
import com.server.edge.gallery.customtasks.common.CustomTaskData
import com.server.edge.gallery.data.Category
import com.server.edge.gallery.data.Model
import com.server.edge.gallery.data.Task
import com.server.edge.gallery.ui.modelmanager.ModelInitializationStatusType
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import dagger.multibindings.IntoSet
import java.io.File
import javax.inject.Inject
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

private const val TAG = "EmbeddingModelTask"

private data class EmbeddingModelCandidate(
  val file: File,
  val inputLengths: List<Int>,
  val backends: List<BackendType>,
  val socName: String?,
)

private fun discoverEmbeddingModelCandidates(directory: File): List<EmbeddingModelCandidate> {
  val modelFiles =
    directory.listFiles { file ->
      file.isFile && file.extension.equals("litertlm", ignoreCase = true)
    }.orEmpty().sortedBy { it.name }

  return modelFiles.mapNotNull { modelFile ->
    try {
      ModelInfo.from(modelFile.absolutePath).use { modelInfo ->
        val embeddingInfo = modelInfo as? ModelInfo.Embedding
        if (embeddingInfo == null) {
          Log.d(TAG, "Ignoring non-embedding LiteRT-LM file: ${modelFile.absolutePath}")
          null
        } else {
          val inputLengths = embeddingInfo.signatureSelection()?.toList()?.sorted().orEmpty()
          val backends = modelInfo.supportedBackends(Modality.TEXT)
          val socName = modelInfo.socName(Modality.TEXT)

          if (inputLengths.isEmpty()) {
            Log.w(
              TAG,
              "Ignoring ${modelFile.name}: embedding metadata has no supported text input lengths.",
            )
            null
          } else {
            Log.i(
              TAG,
              "Found embedding model ${modelFile.absolutePath}: input lengths=$inputLengths, " +
                "text backends=$backends, NPU SoC=$socName",
            )
            EmbeddingModelCandidate(
              file = modelFile,
              inputLengths = inputLengths,
              backends = backends,
              socName = socName,
            )
          }
        }
      }
    } catch (e: Exception) {
      Log.w(TAG, "Unable to read LiteRT-LM metadata from ${modelFile.absolutePath}", e)
      null
    }
  }.sortedBy { candidate ->
    // ModelInfo returns each file's backend list in its declared priority order.
    when (candidate.backends.firstOrNull()) {
      BackendType.NPU -> 0
      BackendType.GPU -> 1
      BackendType.CPU -> 2
      null -> 3
    }
  }
}

private fun createBackend(type: BackendType, context: Context): Backend =
  when (type) {
    BackendType.CPU -> Backend.CPU()
    BackendType.GPU -> Backend.GPU()
    BackendType.NPU ->
      Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir)
  }

object EmbeddingModelRuntime {
  const val MODEL_ID = "embeddinggemma-2-740m"

  /** Shared lock prevents inference from racing model initialization or cleanup. */
  val mutex = Mutex()

  @Volatile
  var engine: EmbeddingEngine? = null
}

class EmbeddingModelTask @Inject constructor(
  @ApplicationContext context: Context,
) : CustomTask {
  private val modelDirectory = context.getExternalFilesDir(null) ?: context.filesDir
  private val embeddingModel =
    Model(
      name = EmbeddingModelRuntime.MODEL_ID,
      displayName = "EmbeddingGemma 2 740M",
      info = "On-device text embedding model. Place one or more text-embedding .litertlm files in the app's external files directory: $modelDirectory. The app discovers embedding models from their metadata and selects a compatible backend.",
      localFileRelativeDirPathOverride = ".",
      downloadFileName = "embedding-model.litertlm",
      sizeInBytes = 543522816L,
      showBenchmarkButton = false,
      showRunAgainButton = false,
    )

  override val task: Task =
    Task(
      id = "embedding_models",
      label = "Embeddings",
      category = Category.LLM,
      icon = Icons.Outlined.TextFields,
      description = "Load and manage the on-device EmbeddingGemma model used by the OpenAI-compatible embeddings API.",
      shortDescription = "On-device text embeddings",
      models = mutableListOf(embeddingModel),
    )

  override fun initializeModelFn(
    context: Context,
    coroutineScope: CoroutineScope,
    model: Model,
    onDone: (error: String) -> Unit,
  ) {
    coroutineScope.launch(Dispatchers.IO) {
      try {
        EmbeddingModelRuntime.mutex.withLock {
          val candidates = discoverEmbeddingModelCandidates(modelDirectory)
          check(candidates.isNotEmpty()) {
            val files =
              modelDirectory.listFiles { file ->
                file.isFile && file.extension.equals("litertlm", ignoreCase = true)
              }.orEmpty().joinToString { it.name }
            "No valid text embedding .litertlm model was found in ${modelDirectory.absolutePath}. " +
              "LiteRT-LM files found: ${files.ifEmpty { "none" }}."
          }

          val deviceSoc = Build.SOC_MODEL.orEmpty()
          val isQualcommDevice =
            Build.SOC_MANUFACTURER.contains("Qualcomm", ignoreCase = true) ||
              deviceSoc.startsWith("SM", ignoreCase = true)
          Log.i(
            TAG,
            "Device SoC: manufacturer=${Build.SOC_MANUFACTURER}, model=$deviceSoc; " +
              "Qualcomm NPU probing=${isQualcommDevice}",
          )

          // Qualcomm AOT bundles can contain a QNN dispatch context without declaring NPU in
          // ModelInfo.supportedBackends(). Probe NPU first on the matching SoC, then fall back
          // to the model's declared CPU/GPU backends.
          val npuCandidates =
            candidates.filter { candidate ->
              val modelSoc = candidate.socName
              when {
                !modelSoc.isNullOrBlank() -> modelSoc.equals(deviceSoc, ignoreCase = true)
                else -> isQualcommDevice || BackendType.NPU in candidate.backends
              }
            }.sortedByDescending { candidate ->
              candidate.socName?.equals(deviceSoc, ignoreCase = true) == true ||
                candidate.file.name.contains(deviceSoc, ignoreCase = true)
            }

          val backendAttempts =
            buildList {
              npuCandidates.forEach { add(it to BackendType.NPU) }
              candidates.forEach { candidate ->
                candidate.backends
                  .filter { it != BackendType.NPU }
                  .forEach { backend -> add(candidate to backend) }
              }
            }

          var loaded = false
          var lastError: Exception? = null

          for ((candidate, backendType) in backendAttempts) {
              var initializedEngine: EmbeddingEngine? = null
              try {
                Log.i(
                  TAG,
                  "Initializing ${candidate.file.name} with backend=$backendType, " +
                    "maxInputLength=${candidate.inputLengths.max()}",
                )
                initializedEngine =
                  EmbeddingEngine(
                    EmbeddingEngineConfig(
                      modelPath = candidate.file.absolutePath,
                      backend = createBackend(backendType, context),
                      cacheDir = context.cacheDir.absolutePath,
                      maxInputLength = candidate.inputLengths.max(),
                    )
                  )
                initializedEngine.initialize()

                model.instance = initializedEngine
                EmbeddingModelRuntime.engine = initializedEngine
                Log.i(
                  TAG,
                  "Loaded ${model.name} from ${candidate.file.absolutePath} using $backendType",
                )
                loaded = true
                break
              } catch (e: Exception) {
                initializedEngine?.let { engine -> runCatching { engine.close() } }
                lastError = e
                Log.e(
                  TAG,
                  "Failed to initialize ${candidate.file.name} with $backendType; " +
                    "trying the next supported backend or model variant.",
                  e,
                )
              }
          }

          if (!loaded) {
            throw IllegalStateException(
              "All compatible embedding model variants and their declared backends failed to initialize.",
              lastError,
            )
          }
        }
        onDone("")
      } catch (e: Exception) {
        model.instance = null
        EmbeddingModelRuntime.engine = null
        Log.e(TAG, "Failed to initialize ${model.name}", e)
        onDone(e.message ?: "Failed to initialize embedding model")
      }
    }
  }

  override fun cleanUpModelFn(
    context: Context,
    coroutineScope: CoroutineScope,
    model: Model,
    onDone: () -> Unit,
  ) {
    coroutineScope.launch(Dispatchers.IO) {
      try {
        EmbeddingModelRuntime.mutex.withLock {
          val loadedEngine = model.instance as? EmbeddingEngine
          if (loadedEngine?.isInitialized() == true) {
            loadedEngine.close()
          }
          if (EmbeddingModelRuntime.engine === loadedEngine) {
            EmbeddingModelRuntime.engine = null
          }
          model.instance = null
        }
        Log.i(TAG, "Unloaded ${model.name}")
      } catch (e: Exception) {
        Log.e(TAG, "Failed to clean up ${model.name}", e)
      } finally {
        onDone()
      }
    }
  }

  @Composable
  override fun MainScreen(data: Any) {
    val modelManagerViewModel = (data as CustomTaskData).modelManagerViewModel
    val uiState by modelManagerViewModel.uiState.collectAsState()
    val loaded =
      uiState.modelInitializationStatus[EmbeddingModelRuntime.MODEL_ID]?.status ==
        ModelInitializationStatusType.INITIALIZED

    Column(
      modifier = Modifier.padding(24.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      Text("EmbeddingGemma 2 740M", style = MaterialTheme.typography.titleLarge)
      Text(
        if (loaded) {
          "Loaded and available at POST /v1/embeddings."
        } else {
          "Load this model from its model card to enable POST /v1/embeddings."
        }
      )
      Text("OpenAI model ID: ${EmbeddingModelRuntime.MODEL_ID}")
    }
  }
}

@Module
@InstallIn(SingletonComponent::class)
internal object EmbeddingModelTaskModule {
  @Provides
  @IntoSet
  fun provideTask(@ApplicationContext context: Context): CustomTask = EmbeddingModelTask(context)
}
